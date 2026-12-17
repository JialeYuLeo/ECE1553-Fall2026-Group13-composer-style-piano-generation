"""Music-quality measurements for generated MIDI, compared with real MAESTRO music of the
same composer. Works for any model that writes MIDI files plus a manifest.csv with
`composer` and `midi_path` columns (the same input as score.py; `model`, `guidance` and
`sample_id` are used when present).

    # once: features of real MAESTRO clips (train = reference, test = real-vs-real baseline)
    python -m style_eval.quality build --data-root . --out quality_ref
    # any number of runs
    python -m style_eval.quality score --reference quality_ref \
        --manifest generated/tf_base/manifest.csv gnm/samples/x/manifest.csv --out quality_report

Every sample is cut into the same 30-second clips as the style evaluator (score.py), and
real performances are cut the same way, so short samples and long performances are compared
like for like. Per clip:

  pitch     pitch_class_entropy (bits; 3.58 = all 12 equally used), pitch_range, pitch_mean,
            unique_pitches
  rhythm    notes_per_s, onsets_per_s, ioi_median_s (gap between onsets), ioi_cv (spread of
            the gaps; low = metronomic), duration_median_s, polyphony (notes sounding at each
            onset), silence_ratio, groove_consistency (how alike the onset patterns of the
            file's bars are; 1 = every bar the same rhythm)
  dynamics  velocity_mean, velocity_std (0 = one loudness throughout)
  structure repetition_short/_mid/_long (share of 2/4/8-second stretches whose harmony
            (pitch-class content) closely repeats an earlier, non-overlapping stretch),
            melody_ngram_repeat (share of the top line's 4-interval patterns that recur),
            max_loop_s (longest run of near-identical consecutive 2-second windows: catches a
            model stuck in a loop)
Per sample (whole file): validity checks (too few notes, notes outside the piano range,
zero-length or very long notes, duplicated notes, unreadable file).

score writes
  quality_samples.csv  one row per sample: mean of its clips' features + validity
  quality_summary.csv  one row per run x composer [x guidance], plus an `all` row per run
      that pools every composer against all real music (use it for unconditional models):
        mean of each feature (`<f>`), overlap with the real distribution (`oa_<f>`, 0-1,
        higher = closer; Yang & Lerch 2020 style overlapping area of kernel density
        estimates) and KL divergence (`kl_<f>`, lower = closer), their means over all
        features (`oa_mean`, `kl_mean`), the pitch-class-profile distance (`pch_js`,
        Jensen-Shannon, bits), and the same numbers for an equal number of real *test*
        clips against the train clips (`real_oa_mean`, `real_kl_mean`, `real_pch_js`): the
        value genuine unseen music of that composer gets. Validity rates per group.
  reference_stats.csv  mean of each feature for the real music of every composer

Views (--view at build time; scoring uses the reference's view, see canonical.py): with
`notes` or `grid`, the real reference and every generated file get the sustain pedal written
into note lengths and one velocity (and, for `grid`, timing on a 125 ms grid) before they are
measured. Models are then compared on the same footing whatever MIDI they write, the pedal
no longer biases note length / polyphony / silence, and the dynamics group is left out (it is
constant by construction). Validity is always checked on the original file.

Groove depends on the file's own bars. MAESTRO performances and models trained on them
(REMI on the nominal 120 BPM grid) use clock bars, re-timed or score-like models use
musical bars, so compare groove only between outputs with the same kind of bars.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .canonical import VIEWS, canonicalize
from .clips import clip_midi, resolve_midi
from .labels import LABELS, to_label

PIANO_LOW, PIANO_HIGH = 21, 108
WINDOW_S = 2.0                      # structure windows
ONSET_TOL = 0.03                    # notes within 30 ms count as one onset (chord)
FEATURES = [
    "pitch_class_entropy", "pitch_range", "pitch_mean", "unique_pitches",
    "notes_per_s", "onsets_per_s", "ioi_median_s", "ioi_cv", "duration_median_s",
    "polyphony", "silence_ratio", "groove_consistency",
    "velocity_mean", "velocity_std",
    "repetition_short", "repetition_mid", "repetition_long", "melody_ngram_repeat", "max_loop_s",
]
GROUPS = {
    "pitch": ["pitch_class_entropy", "pitch_range", "pitch_mean", "unique_pitches"],
    "rhythm": ["notes_per_s", "onsets_per_s", "ioi_median_s", "ioi_cv", "duration_median_s",
               "polyphony", "silence_ratio", "groove_consistency"],
    "dynamics": ["velocity_mean", "velocity_std"],
    "structure": ["repetition_short", "repetition_mid", "repetition_long", "melody_ngram_repeat",
                  "max_loop_s"],
}
def active_features(view: str) -> list[str]:
    """Measurements compared with the real distribution in this view (dynamics are constant
    outside the performance view)."""
    return FEATURES if view == "performance" else [f for f in FEATURES if f not in GROUPS["dynamics"]]


VALIDITY = ["n_notes", "duration_s", "too_few_notes", "out_of_range_share", "zero_length_share",
            "long_note_share", "duplicate_share", "unreadable"]


# --------------------------------------------------------------------------- features

def _notes(score_seconds):
    rows = [(n.time, n.duration, n.pitch, n.velocity)
            for t in score_seconds.tracks if not t.is_drum for n in t.notes]
    if not rows:
        return np.zeros((0, 4))
    a = np.asarray(rows, dtype=float)
    return a[np.argsort(a[:, 0], kind="stable")]


def _onset_groups(on):
    """Start index of each onset group (notes within ONSET_TOL of the group's first note)."""
    starts, last = [], -1e9
    for i, t in enumerate(on):
        if t - last > ONSET_TOL:
            starts.append(i)
            last = t
    return np.asarray(starts, dtype=int)


def _chroma_windows(n, end):
    """(W, 12) pitch-class content per WINDOW_S window, weighted by sounding time."""
    W = max(1, int(np.ceil(end / WINDOW_S)))
    ch = np.zeros((W, 12))
    for t, d, p, _ in n:
        s, e = t, t + max(d, 0.05)
        for w in range(int(s // WINDOW_S), min(W, int(np.ceil(e / WINDOW_S)))):
            lo, hi = max(s, w * WINDOW_S), min(e, (w + 1) * WINDOW_S)
            if hi > lo:
                ch[w, int(p) % 12] += hi - lo
    return ch


def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def _repetition(ch, span, thr=0.9):
    """Share of `span`-window stretches whose chroma closely matches an earlier stretch that
    doesn't overlap it."""
    W = len(ch)
    if W < 2 * span:
        return np.nan
    seg = [ch[i:i + span].ravel() for i in range(W - span + 1)]
    hits, total = 0, 0
    for i in range(span, len(seg)):
        if not seg[i].any():
            continue
        total += 1
        if any(_cos(seg[i], seg[j]) >= thr for j in range(0, i - span + 1)):
            hits += 1
    return hits / total if total else np.nan


def _max_loop(ch, counts, thr=0.98):
    """Longest run (seconds) of windows near-identical to the window 1 or 2 before."""
    best = run = 0
    for i in range(1, len(ch)):
        same = any(i - k >= 0 and ch[i].any() and _cos(ch[i], ch[i - k]) >= thr
                   and abs(counts[i] - counts[i - k]) <= 1 for k in (1, 2))
        run = run + 1 if same else 0
        best = max(best, run)
    return best * WINDOW_S


def _groove(score_ticks, grid_per_quarter=4):
    """Mean pairwise similarity of the bars' onset patterns (Wu & Yang 2020), on the
    file's own bars (time signatures; 4/4 if none)."""
    tpq = score_ticks.ticks_per_quarter
    on = sorted(n.time for t in score_ticks.tracks if not t.is_drum for n in t.notes)
    if len(on) < 2:
        return np.nan
    end = on[-1] + 1
    ts = sorted((t.time, t.numerator, t.denominator) for t in score_ticks.time_signatures) or [(0, 4, 4)]
    if ts[0][0] > 0:
        ts.insert(0, (0, ts[0][1], ts[0][2]))
    bars = []                                                # (start, length, positions)
    for k, (t0, num, den) in enumerate(ts):
        t1 = ts[k + 1][0] if k + 1 < len(ts) else end
        blen = int(round(tpq * 4 * num / den))
        pos = max(1, int(round(grid_per_quarter * 4 * num / den)))
        b = t0
        while b < t1 and blen > 0:
            bars.append((b, blen, pos))
            b += blen
    pats = []
    on = np.asarray(on)
    for b, blen, pos in bars:
        m = (on >= b) & (on < b + blen)
        if not m.any():
            continue
        v = np.zeros(pos, dtype=bool)
        v[np.minimum(((on[m] - b) / blen * pos).astype(int), pos - 1)] = True
        pats.append(v)
    if len(pats) < 2:
        return np.nan
    sims = [1.0 - np.mean(pats[i] != pats[j]) for i in range(len(pats)) for j in range(i + 1, len(pats))
            if len(pats[i]) == len(pats[j])]
    return float(np.mean(sims)) if sims else np.nan


def clip_features(path) -> dict:
    """Features of one clip (a MIDI file); NaN where a feature is undefined."""
    from symusic import Score
    st = Score(str(path))
    n = _notes(st.to("second"))
    f = {k: np.nan for k in FEATURES}
    if len(n) < 2:
        return f
    on, du, pi, ve = n[:, 0] - n[:, 0].min(), np.maximum(n[:, 1], 0), n[:, 2].astype(int), n[:, 3]
    n = np.column_stack([on, du, pi, ve])
    end = float(np.max(on + du))
    span = max(end, 1e-3)
    pc = np.bincount(pi % 12, minlength=12).astype(float)
    p = pc / pc.sum()
    f["pitch_class_entropy"] = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    f["pitch_range"] = float(pi.max() - pi.min())
    f["pitch_mean"] = float(pi.mean())
    f["unique_pitches"] = float(len(np.unique(pi)))
    g = _onset_groups(on)
    ot = on[g]
    f["notes_per_s"] = len(n) / span
    f["onsets_per_s"] = len(g) / span
    ioi = np.diff(ot)
    if len(ioi):
        f["ioi_median_s"] = float(np.median(ioi))
        f["ioi_cv"] = float(np.std(ioi) / max(np.mean(ioi), 1e-6))
    f["duration_median_s"] = float(np.median(du))
    f["polyphony"] = float(np.mean([np.sum((on <= t + 1e-6) & (on + du > t)) for t in ot]))
    iv = sorted(zip(on, on + du))                            # sounding time / total
    covered, cs, ce = 0.0, iv[0][0], iv[0][1]
    for s, e in iv[1:]:
        if s > ce:
            covered += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    covered += ce - cs
    f["silence_ratio"] = float(max(0.0, 1 - covered / span))
    f["groove_consistency"] = _groove(st)
    f["velocity_mean"] = float(ve.mean())
    f["velocity_std"] = float(ve.std())
    ch = _chroma_windows(n, end)
    counts = np.bincount(np.minimum((on // WINDOW_S).astype(int), len(ch) - 1), minlength=len(ch))
    f["repetition_short"] = _repetition(ch, 1)
    f["repetition_mid"] = _repetition(ch, 2)
    f["repetition_long"] = _repetition(ch, 4)
    f["max_loop_s"] = _max_loop(ch, counts)
    top = np.array([pi[g[k]:(g[k + 1] if k + 1 < len(g) else len(pi))].max() for k in range(len(g))])
    iv = np.diff(top)
    grams = [tuple(iv[i:i + 4]) for i in range(len(iv) - 3)]
    if grams:
        from collections import Counter
        c = Counter(grams)
        f["melody_ngram_repeat"] = float(sum(v for v in c.values() if v > 1) / len(grams))
    f["_pch"] = p.tolist()
    return f


def file_validity(path, min_notes=10) -> dict:
    """Checks on the whole generated file."""
    from symusic import Score
    try:
        n = _notes(Score(str(path)).to("second"))
    except Exception:
        return {"n_notes": 0, "duration_s": 0.0, "too_few_notes": True, "out_of_range_share": np.nan,
                "zero_length_share": np.nan, "long_note_share": np.nan, "duplicate_share": np.nan,
                "unreadable": True}
    k = len(n)
    if k == 0:
        return {"n_notes": 0, "duration_s": 0.0, "too_few_notes": True, "out_of_range_share": np.nan,
                "zero_length_share": np.nan, "long_note_share": np.nan, "duplicate_share": np.nan,
                "unreadable": False}
    key = np.round(n[:, 0], 3) * 1000 + n[:, 2]
    return {"n_notes": k, "duration_s": float(np.max(n[:, 0] + n[:, 1]) - n[:, 0].min()),
            "too_few_notes": k < min_notes,
            "out_of_range_share": float(np.mean((n[:, 2] < PIANO_LOW) | (n[:, 2] > PIANO_HIGH))),
            "zero_length_share": float(np.mean(n[:, 1] < 1e-3)),
            "long_note_share": float(np.mean(n[:, 1] > 8.0)),
            "duplicate_share": float(1 - len(np.unique(key)) / k),
            "unreadable": False}


# --------------------------------------------------------------------------- comparisons

def _kde(x, grid, bw_floor):
    from scipy.stats import gaussian_kde
    x = np.asarray(x, dtype=float)
    if len(x) >= 3 and np.std(x) > bw_floor:
        try:
            return gaussian_kde(x)(grid)
        except Exception:
            pass
    s = max(np.std(x), bw_floor)                            # near-constant: a narrow bump per value
    d = np.exp(-0.5 * ((grid[:, None] - x[None, :]) / s) ** 2).sum(1)
    return d


def overlap_kl(gen, real, n_grid=512):
    """Overlapping area (0-1) and KL(gen || real) of two 1-D samples' density estimates."""
    gen, real = np.asarray(gen, float), np.asarray(real, float)
    gen, real = gen[np.isfinite(gen)], real[np.isfinite(real)]
    if len(gen) < 2 or len(real) < 2:
        return np.nan, np.nan
    pooled = np.concatenate([gen, real])
    scale = np.std(pooled) or (abs(np.mean(pooled)) * 0.01 + 1e-6)
    floor = scale * 0.05
    lo, hi = pooled.min() - 3 * scale, pooled.max() + 3 * scale
    grid = np.linspace(lo, hi, n_grid)
    dx = grid[1] - grid[0]
    p, q = _kde(gen, grid, floor), _kde(real, grid, floor)
    p, q = p / (p.sum() * dx), q / (q.sum() * dx)
    oa = float(np.minimum(p, q).sum() * dx)
    eps = 1e-10
    kl = float(np.sum(p * np.log((p + eps) / (q + eps))) * dx)
    return oa, max(kl, 0.0)


def js_bits(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a / a.sum(), b / b.sum()
    m = (a + b) / 2
    kl = lambda x, y: float(np.sum(x[x > 0] * np.log2(x[x > 0] / y[x > 0])))
    return 0.5 * kl(a, m) + 0.5 * kl(b, m)


def compare(gen: pd.DataFrame, real: pd.DataFrame, features=FEATURES) -> dict:
    out = {}
    oas, kls = [], []
    for f in features:
        oa, kl = overlap_kl(gen[f], real[f])
        out[f"oa_{f}"], out[f"kl_{f}"] = oa, kl
        if np.isfinite(oa):
            oas.append(oa); kls.append(kl)
    out["oa_mean"] = float(np.mean(oas)) if oas else np.nan
    out["kl_mean"] = float(np.mean(kls)) if kls else np.nan
    for grp, fs in GROUPS.items():
        v = [out[f"oa_{f}"] for f in fs if f"oa_{f}" in out and np.isfinite(out[f"oa_{f}"])]
        out[f"oa_{grp}"] = float(np.mean(v)) if v else np.nan
    gp = np.mean(np.stack(gen["_pch"].map(np.asarray)), 0)
    rp = np.mean(np.stack(real["_pch"].map(np.asarray)), 0)
    out["pch_js"] = js_bits(gp, rp)
    return out


def real_baseline(test: pd.DataFrame, train: pd.DataFrame, n: int, draws: int = 5, seed: int = 0,
                  features=FEATURES) -> dict:
    """The same comparison for n real test clips against the train clips, averaged over draws."""
    rng = np.random.default_rng(seed)
    if len(test) < 2 or n < 2:
        return {}
    res = [compare(test.iloc[rng.choice(len(test), min(n, len(test)), replace=False)], train, features)
           for _ in range(draws)]
    keys = ["oa_mean", "kl_mean", "pch_js"] + [f"oa_{g}" for g in GROUPS]
    return {f"real_{k}": float(np.nanmean([r[k] for r in res])) for k in keys}


# --------------------------------------------------------------------------- build / score

def _feature_rows(paths, meta):
    rows = []
    for c in paths:
        f = clip_features(c)
        rows.append({**meta, "clip": Path(c).name, **f})
    return rows


def build(a):
    root, out = Path(a.data_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for split in ("train", "test"):
            f = out / f"features_{split}.json"
            if f.exists():
                cached = json.loads(f.read_text()).get("view", "performance")
                if cached != a.view:
                    raise SystemExit(f"{f} was built with --view {cached}; use another --out for {a.view}")
                print(f"{f} exists; reusing")
                continue
            df = pd.read_csv(root / "data" / "processed" / f"{split}.csv", encoding="utf-8-sig")
            if a.max_pieces:
                df = df.groupby(df["composer"].map(to_label), group_keys=False).head(a.max_pieces)
            rows = []
            for i, r in enumerate(df.itertuples()):
                lab = to_label(r.composer)
                if lab not in LABELS:
                    continue
                src = canonicalize(root / r.midi_path, Path(tmp) / "canon" / f"{r.sample_id}.mid", a.view)
                clips = clip_midi(src, Path(tmp) / split, a.clip_seconds, a.max_clips,
                                  prefix=r.sample_id)
                rows += _feature_rows(clips, {"label": lab, "piece": r.sample_id})
                if (i + 1) % 100 == 0:
                    print(f"  {split}: {i + 1}/{len(df)} pieces, {len(rows)} clips", flush=True)
            f.write_text(json.dumps({"clip_seconds": a.clip_seconds, "view": a.view, "rows": rows}))
            print(f"{split}: {len(rows)} clips -> {f}")
    tr = _load_ref(out, "train")
    stats = tr.groupby("label")[FEATURES].mean().round(4)
    stats.loc["all"] = tr[FEATURES].mean().round(4)
    stats.to_csv(out / "reference_stats.csv")
    print(stats.T.to_string())


def _load_ref(ref_dir, split):
    d = json.loads((Path(ref_dir) / f"features_{split}.json").read_text())
    return pd.DataFrame(d["rows"])


def score(a):
    ref = Path(a.reference)
    meta_ref = json.loads((ref / "features_train.json").read_text())
    clip_seconds, view = meta_ref["clip_seconds"], meta_ref.get("view", "performance")
    feats_used = active_features(view)
    print(f"view: {view}")
    tr, te = _load_ref(ref, "train"), _load_ref(ref, "test")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clip_rows, sample_rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for m in a.manifest:
            df = pd.read_csv(m, keep_default_na=False)
            run = Path(m).parent.name
            for i, r in enumerate(df.itertuples()):
                lab = to_label(r.composer)             # none/liszt: compared only in the `all` row
                sid = str(getattr(r, "sample_id", "") or Path(r.midi_path).stem)
                g = pd.to_numeric(getattr(r, "guidance", np.nan), errors="coerce")
                meta = {"manifest": m, "run": run, "model": getattr(r, "model", run) or run,
                        "sample_id": sid, "requested": lab, "guidance": g}
                path = resolve_midi(r.midi_path, m)
                val = file_validity(path, a.min_notes)
                clips = []
                if not (val["unreadable"] or val["too_few_notes"]):
                    try:
                        src = canonicalize(path, Path(tmp) / "canon" / run / f"{i}.mid", view)
                        clips = clip_midi(src, Path(tmp) / run, clip_seconds, a.max_clips,
                                          min_notes=a.min_notes, prefix=f"{run}_{i}")
                    except Exception as err:
                        print(f"skip {path}: {err}")
                rows = _feature_rows(clips, meta)
                clip_rows += rows
                feats = pd.DataFrame(rows)[FEATURES].mean().to_dict() if rows else {k: np.nan for k in FEATURES}
                sample_rows.append({**meta, **val, "n_clips": len(rows), **feats})
    S = pd.DataFrame(sample_rows)
    C = pd.DataFrame(clip_rows)
    S.to_csv(out / "quality_samples.csv", index=False)

    S["guidance"] = pd.to_numeric(S["guidance"], errors="coerce")
    has_g = S["guidance"].notna().any()
    keys = ["run", "requested"] + (["guidance"] if has_g else [])
    summary = []

    def add(rec, s_grp, c_grp, real_tr, real_te):
        rec.update({"n_samples": len(s_grp), "n_clips": len(c_grp),
                    "invalid_share": float((s_grp["too_few_notes"].astype(bool) |
                                            s_grp["unreadable"].astype(bool)).mean()),
                    "out_of_range_share": float(s_grp["out_of_range_share"].mean()),
                    "zero_length_share": float(s_grp["zero_length_share"].mean()),
                    "long_note_share": float(s_grp["long_note_share"].mean()),
                    "duplicate_share": float(s_grp["duplicate_share"].mean())})
        if len(c_grp):
            rec.update({f: float(c_grp[f].mean()) for f in FEATURES})
        if len(c_grp) >= a.min_compare and len(real_tr):
            rec.update(compare(c_grp, real_tr, feats_used))
            rec.update(real_baseline(real_te, real_tr, len(c_grp), features=feats_used))
        summary.append(rec)

    for k, s_grp in S.groupby(keys, dropna=False):
        k = k if isinstance(k, tuple) else (k,)
        rec = dict(zip(keys, k))
        mask = np.ones(len(C), dtype=bool) if C.empty else np.logical_and.reduce(
            [(C[c].isna() & pd.isna(v)) | (C[c] == v) for c, v in rec.items()])
        c_grp = C[mask] if not C.empty else C
        lab = rec["requested"]
        real_tr = tr[tr.label == lab] if lab in LABELS else tr.iloc[0:0]
        real_te = te[te.label == lab] if lab in LABELS else te.iloc[0:0]
        add(rec, s_grp, c_grp, real_tr, real_te)
    # every composer pooled against all real music (also the row for unconditional models)
    pk = ["run"] + (["guidance"] if has_g else [])
    for k, s_grp in S.groupby(pk, dropna=False):
        k = k if isinstance(k, tuple) else (k,)
        rec = dict(zip(pk, k)); rec["requested"] = "all"
        mask = np.ones(len(C), dtype=bool) if C.empty else np.logical_and.reduce(
            [(C[c].isna() & pd.isna(v)) | (C[c] == v) for c, v in rec.items() if c != "requested"])
        add(rec, s_grp, C[mask] if not C.empty else C, tr, te)
    Sm = pd.DataFrame(summary)
    Sm.insert(0, "view", view)
    Sm.to_csv(out / "quality_summary.csv", index=False)
    stats = tr.groupby("label")[FEATURES].mean()
    stats.loc["all"] = tr[FEATURES].mean()
    stats.round(4).to_csv(out / "reference_stats.csv")
    show = [c for c in keys + ["n_samples", "invalid_share", "oa_mean", "real_oa_mean", "oa_pitch",
                               "oa_rhythm", "oa_dynamics", "oa_structure", "pch_js", "real_pch_js",
                               "repetition_mid", "max_loop_s"] if c in Sm]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(Sm[show].round(3).to_string(index=False))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="features of real MAESTRO clips (once)")
    b.add_argument("--data-root", default=".")
    b.add_argument("--out", required=True)
    b.add_argument("--clip-seconds", type=float, default=30.0)
    b.add_argument("--max-clips", type=int, default=8, help="clips per performance")
    b.add_argument("--max-pieces", type=int, default=0, help="debug: pieces per label per split")
    b.add_argument("--view", choices=VIEWS, default="performance",
                   help="normalise clips first (canonical.py); use a separate --out per view")
    s = sub.add_parser("score", help="measure generated runs")
    s.add_argument("--reference", required=True, help="folder written by `build`")
    s.add_argument("--manifest", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--max-clips", type=int, default=2, help="clips per generated sample")
    s.add_argument("--min-notes", type=int, default=10)
    s.add_argument("--min-compare", type=int, default=10,
                   help="clips needed in a group before comparing it with the real distribution")
    a = p.parse_args(argv)
    build(a) if a.cmd == "build" else score(a)


if __name__ == "__main__":
    main()
