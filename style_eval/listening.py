"""Blind listening test: build a shuffled, anonymised clip set from any runs, then score the
listeners' answers and check them against the automatic measurements.

    # 1. build the set (2 samples per run x composer [x guidance], plus real MAESTRO controls)
    python -m style_eval.listening make --manifest generated/tf_base/manifest.csv \
        gnm/samples/x/manifest.csv --out listening_set --per-group 2 --seconds 20 \
        --real-per-composer 2 --data-root . --render
    # 2. each listener fills a copy of listening_set/responses_template.csv
    # 3. score
    python -m style_eval.listening score --set listening_set --responses answers/*.csv \
        --quality-samples quality_report/quality_samples.csv --style-samples style_report/samples.csv \
        --out listening_report

make writes clips/clip_001.mid ... (and .wav with --render, which needs fluidsynth and a
General MIDI soundfont), key.csv (which run, composer and sample each clip is: keep it away
from listeners), responses_template.csv (clip_id, rater, guessed_composer, quality_1to5,
comment) and instructions.md. Every clip is cut to the same length from the start of the
sample. Real MAESTRO test excerpts (run `real_maestro`) are controls: they show how well the
listeners can name composers at all and what rating real music gets.

score writes
  listening_runs.csv          per run x composer [x guidance]: ratings, listener composer
                              accuracy, mean quality with a 95% interval
  listening_agreement.csv     between raters: share of clips where two raters named the
                              same composer, Spearman correlation of their quality ratings
  listening_correlations.csv  per clip, Spearman correlation between the mean quality rating
                              and each automatic measurement, and between listener composer
                              accuracy and the evaluator's P(requested composer); per run,
                              listener accuracy vs evaluator probe accuracy. These say which
                              measurements agree with the listeners.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .clips import resolve_midi
from .labels import LABELS, to_label

CHOICES = ["bach", "beethoven", "chopin", "schubert", "other"]


def _cut(src, dst, seconds):
    from symusic import Score
    s = Score(str(src)).to("second")
    t0 = min((n.time for t in s.tracks for n in t.notes), default=0.0)
    s.clip(t0, t0 + seconds, clip_end=True).shift_time(-t0).to("tick").dump_midi(str(dst))


def _render(mid, wav, soundfont):
    subprocess.run(["fluidsynth", "-ni", "-q", "-F", str(wav), "-r", "22050", soundfont, str(mid)],
                   check=True, capture_output=True)


def make(a):
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose a new folder (key.csv would be overwritten)")
    (out / "clips").mkdir(parents=True, exist_ok=True)
    picks = []
    for m in a.manifest:
        df = pd.read_csv(m, keep_default_na=False)
        run = Path(m).parent.name
        df["requested"] = df["composer"].map(to_label)
        df["guidance"] = pd.to_numeric(df.get("guidance", pd.Series([np.nan] * len(df))), errors="coerce")
        for _, g in df.groupby(["requested", "guidance"], dropna=False):
            take = g.iloc[rng.choice(len(g), min(a.per_group, len(g)), replace=False)]
            for r in take.itertuples():
                picks.append({"source": "generated", "run": run, "model": getattr(r, "model", run) or run,
                              "requested": r.requested, "guidance": r.guidance,
                              "sample_id": str(getattr(r, "sample_id", "") or Path(r.midi_path).stem),
                              "midi_path": str(resolve_midi(r.midi_path, m))})
    if a.real_per_composer:
        root = Path(a.data_root)
        test = pd.read_csv(root / "data" / "processed" / "test.csv", encoding="utf-8-sig")
        test["requested"] = test["composer"].map(to_label)
        for lab in LABELS:
            g = test[test.requested == lab]
            for r in g.iloc[rng.choice(len(g), min(a.real_per_composer, len(g)), replace=False)].itertuples():
                picks.append({"source": "real", "run": "real_maestro", "model": "real_maestro",
                              "requested": lab, "guidance": np.nan, "sample_id": r.sample_id,
                              "midi_path": str(root / r.midi_path), "real_offset_s": None})
    order = rng.permutation(len(picks))
    soundfont = a.soundfont if a.render else None
    if soundfont and not shutil.which("fluidsynth"):
        raise SystemExit("--render needs fluidsynth (Colab: apt-get install fluidsynth fluid-soundfont-gm)")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, i in enumerate(order, 1):
            p = dict(picks[i])
            cid = f"clip_{k:03d}"
            src = p["midi_path"]
            if p["source"] == "real":                    # a random excerpt from inside the piece
                from symusic import Score
                s = Score(src).to("second")
                start = float(rng.uniform(0, max(0.0, s.end() - a.seconds - 1)))
                tmp_mid = Path(tmp) / f"{cid}.mid"
                s.clip(start, start + a.seconds, clip_end=True).shift_time(-start).to("tick").dump_midi(str(tmp_mid))
                p["real_offset_s"] = round(start, 1)
                src = tmp_mid
            dst = out / "clips" / f"{cid}.mid"
            _cut(src, dst, a.seconds)
            if soundfont:
                _render(dst, out / "clips" / f"{cid}.wav", soundfont)
            rows.append({"clip_id": cid, **p})
    key = pd.DataFrame(rows)
    key.to_csv(out / "key.csv", index=False)
    pd.DataFrame({"clip_id": key["clip_id"], "rater": "", "guessed_composer": "", "quality_1to5": "",
                  "comment": ""}).to_csv(out / "responses_template.csv", index=False)
    (out / "instructions.md").write_text(
        f"# Listening test\n\n{len(key)} clips of about {a.seconds:g} seconds, in random order "
        f"(`clips/`). For each clip, fill one row of a copy of `responses_template.csv`:\n\n"
        f"- `rater`: your initials (the same on every row)\n"
        f"- `guessed_composer`: one of {', '.join(CHOICES)} (other = any other composer)\n"
        f"- `quality_1to5`: how good it sounds as piano music, ignoring which composer it is "
        f"(1 = not music, 3 = plausible but flawed, 5 = could be a real performance)\n"
        f"- `comment`: optional\n\nSome clips are real recordings and some are generated. "
        f"Don't open `key.csv`.\n")
    print(f"{len(key)} clips ({(key.source == 'real').sum()} real) -> {out}")
    print(key.groupby(["run", "requested"]).size().to_string())


def _ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def _spearman(x, y):
    from scipy.stats import spearmanr
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return np.nan, np.nan, int(m.sum())
    r = spearmanr(x[m], y[m])
    return float(r.statistic), float(r.pvalue), int(m.sum())


def score(a):
    key = pd.read_csv(Path(a.set) / "key.csv", keep_default_na=False)
    key["guidance"] = pd.to_numeric(key["guidance"], errors="coerce")
    R = pd.concat([pd.read_csv(f, keep_default_na=False) for f in a.responses], ignore_index=True)
    R = R[R["guessed_composer"].astype(str).str.strip().ne("") | R["quality_1to5"].astype(str).str.strip().ne("")]
    R["rater"] = R["rater"].astype(str).str.strip().replace("", "anon")
    R["guess"] = R["guessed_composer"].map(lambda s: to_label(s) if str(s).strip() else "")
    R["quality"] = pd.to_numeric(R["quality_1to5"], errors="coerce")
    D = R.merge(key, on="clip_id", how="inner")
    if D.empty:
        raise SystemExit("no responses matched key.csv clip ids")
    D["correct"] = np.where(D["guess"].eq(""), np.nan, (D["guess"] == D["requested"]).astype(float))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    keys = ["run", "requested"] + (["guidance"] if D["guidance"].notna().any() else [])
    rows = []
    for grp_keys in (keys, ["run"]):
        for k, g in D.groupby(grp_keys, dropna=False):
            k = k if isinstance(k, tuple) else (k,)
            rec = dict(zip(grp_keys, k))
            if grp_keys == ["run"]:
                rec["requested"] = "all"
            rec.update({"n_clips": g["clip_id"].nunique(), "n_ratings": len(g),
                        "listener_accuracy": float(g["correct"].mean()),
                        "quality_mean": float(g["quality"].mean()), "quality_ci95": _ci(g["quality"])})
            rows.append(rec)
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "listening_runs.csv", index=False)

    agree = []
    raters = sorted(D["rater"].unique())
    for i, r1 in enumerate(raters):
        for r2 in raters[i + 1:]:
            a1 = D[D.rater == r1].set_index("clip_id"); a2 = D[D.rater == r2].set_index("clip_id")
            common = a1.index.intersection(a2.index)
            if len(common) == 0:
                continue
            g1, g2 = a1.loc[common, "guess"], a2.loc[common, "guess"]
            both = (g1 != "") & (g2 != "")
            rho, p, n = _spearman(a1.loc[common, "quality"].to_numpy(float), a2.loc[common, "quality"].to_numpy(float))
            agree.append({"rater_a": r1, "rater_b": r2, "shared_clips": len(common),
                          "same_composer_share": float((g1[both] == g2[both]).mean()) if both.any() else np.nan,
                          "quality_spearman": rho, "quality_p": p})
    pd.DataFrame(agree).to_csv(out / "listening_agreement.csv", index=False)

    per_clip = D.groupby("clip_id").agg(quality=("quality", "mean"), correct=("correct", "mean"),
                                        run=("run", "first"), sample_id=("sample_id", "first"),
                                        source=("source", "first")).reset_index()
    corr = []
    gen = per_clip[per_clip.source == "generated"].copy()
    if a.quality_samples:
        Q = pd.read_csv(a.quality_samples)
        Q["sample_id"] = Q["sample_id"].astype(str)
        J = gen.merge(Q, on=["run", "sample_id"], how="inner")
        from .quality import FEATURES
        for f in FEATURES + ["n_notes", "duplicate_share", "long_note_share"]:
            if f in J:
                rho, p, n = _spearman(J["quality"].to_numpy(float), J[f].to_numpy(float))
                corr.append({"level": "clip", "listener": "quality_mean", "measure": f,
                             "spearman": rho, "p": p, "n": n})
    if a.style_samples:
        St = pd.read_csv(a.style_samples, keep_default_na=False)
        St["sample_id"] = St["sample_id"].astype(str)
        St = St[St.get("status", "ok") == "ok"] if "status" in St else St
        J = gen.merge(St[["run", "sample_id", "p_requested"]], on=["run", "sample_id"], how="inner")
        J["p_requested"] = pd.to_numeric(J["p_requested"], errors="coerce")
        rho, p, n = _spearman(J["correct"].to_numpy(float), J["p_requested"].to_numpy(float))
        corr.append({"level": "clip", "listener": "composer_accuracy", "measure": "evaluator p_requested",
                     "spearman": rho, "p": p, "n": n})
        St["correct_probe"] = (St["predicted"] == St["requested"]).astype(float)
        ev = St.groupby("run")["correct_probe"].mean()
        li = runs[(runs.requested == "all") & (runs.run != "real_maestro")].set_index("run")["listener_accuracy"]
        both = li.index.intersection(ev.index)
        rho, p, n = _spearman(li.loc[both].to_numpy(float), ev.loc[both].to_numpy(float))
        corr.append({"level": "run", "listener": "composer_accuracy", "measure": "evaluator probe accuracy",
                     "spearman": rho, "p": p, "n": n})
    C = pd.DataFrame(corr)
    C.to_csv(out / "listening_correlations.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(runs[runs.requested == "all"].drop(columns=[c for c in ["guidance"] if c in runs]).round(3).to_string(index=False))
        if len(agree):
            print("\n" + pd.DataFrame(agree).round(3).to_string(index=False))
        if len(C):
            print("\n" + C.sort_values("spearman", key=lambda s: -s.abs()).round(3).to_string(index=False))
    print(f"\n{len(D)} ratings from {len(raters)} raters on {D.clip_id.nunique()} clips -> {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="build a blind clip set")
    m.add_argument("--manifest", nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--per-group", type=int, default=2, help="samples per run x composer [x guidance]")
    m.add_argument("--seconds", type=float, default=20.0)
    m.add_argument("--real-per-composer", type=int, default=2, help="real MAESTRO test excerpts (0 = none)")
    m.add_argument("--data-root", default=".", help="for the real excerpts (data/processed/test.csv)")
    m.add_argument("--render", action="store_true", help="also write .wav (needs fluidsynth)")
    m.add_argument("--soundfont", default="/usr/share/sounds/sf2/FluidR3_GM.sf2")
    m.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score", help="score listeners' answers")
    s.add_argument("--set", required=True, help="folder written by `make`")
    s.add_argument("--responses", nargs="+", required=True)
    s.add_argument("--quality-samples", help="quality_samples.csv from style_eval.quality score")
    s.add_argument("--style-samples", help="samples.csv from style_eval.score")
    s.add_argument("--out", required=True)
    a = p.parse_args(argv)
    make(a) if a.cmd == "make" else score(a)


if __name__ == "__main__":
    main()
