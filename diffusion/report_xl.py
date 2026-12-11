"""Assemble overnight results into results/summary.json, results/tables.md and results/plots/*.png.

Safe to re-run after every stage: missing stages are reported as missing.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from . import xl
from .common import default_device, resolve
from .evalxl import OUT, SEEDS, Projector, frechet, music_features
from .judge import CLASSES, load_judge, metrics, onset_raster, predict, wilson

RES = resolve("results")
PLOTS = RES / "plots"
RNG = np.random.default_rng(12345)
RUNG_NAME = {11: "1b", 12: "2b"}  # post-hoc reruns of rungs 1 / 2 with smaller learning rates


ORDER = {0: 0, 1: 1, 11: 2, 2: 3, 12: 4, 3: 5}  # display order: 0, 1, 1b, 2, 2b, 3


def rn(rung: int) -> str:
    return RUNG_NAME.get(rung, str(rung))


def note_set(n: np.ndarray) -> set:
    return {(int(p), int(round(t * 25))) for p, t in zip(n[:, 0], n[:, 1])}


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    x, y = note_set(a), note_set(b)
    return len(x & y) / max(1, len(x | y))


def rasters_of(notes_list) -> np.ndarray:
    return np.stack([onset_raster(n[:, 0].astype(int), n[:, 1]) if len(n) else np.zeros((88, 256), np.uint8)
                     for n in notes_list]) if len(notes_list) else np.zeros((0, 88, 256), np.uint8)


def boot_ci(x: np.ndarray, n: int = 2000) -> list[float]:
    if len(x) == 0:
        return [float("nan")] * 2
    m = RNG.integers(0, len(x), (n, len(x)))
    b = x[m].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def load_real():
    p = resolve(f"{OUT}/real/real.pkl")
    return pickle.load(open(p, "rb")) if p.exists() else None


def load_gen() -> list[dict]:
    recs = [pickle.load(open(p, "rb")) for p in sorted(resolve(f"{OUT}/gen").glob("rung*/*.pkl"))]
    return sorted(recs, key=lambda r: (ORDER.get(r["rung"], r["rung"]), r["label"], r["w"]))


def judge_section(judge, real, dev) -> dict:
    out = {}
    for key in ("raw_test", "recon_test"):
        y = np.array(real["test_y"])
        prob, emb = predict(judge, rasters_of(real[key]), dev)
        m = metrics(y, prob.argmax(1))
        m["recall_ci95"] = {CLASSES[c]: wilson(int(((prob.argmax(1) == c) & (y == c)).sum()), int((y == c).sum()))
                            for c in range(3)}
        out[key] = m
    return out


def gen_section(judge, recs, dev) -> tuple[dict, dict]:
    probs, res = {}, {}
    by_key = {(r["rung"], r["label"], r["w"]): r for r in recs}
    base_rec = by_key.get((0, xl.MAESTRO, 1.0))
    for r in recs:
        p, e = predict(judge, rasters_of(r["notes"]), dev)
        key = (r["rung"], r["label"], r["w"])
        probs[key] = (p, e)
    for (rung, lab, w), (p, _) in probs.items():
        pred = p.argmax(1)
        name = f"rung{rn(rung)}|{xl.LABEL_NAMES[lab]}|w{w:g}"
        d = {"rung": rung, "label": xl.LABEL_NAMES[lab], "w": w, "n": int(len(pred)),
             "pred_mix": {CLASSES[c]: float((pred == c).mean()) for c in range(3)}}
        if lab in xl.COMPOSER_LABELS:
            c = lab - 3
            k = int((pred == c).sum())
            d["judge_acc"] = k / len(pred)
            d["judge_acc_ci95"] = wilson(k, len(pred))
            base = probs.get((0, xl.MAESTRO, 1.0))
            if base is not None:
                lift = p[:, c] - base[0][:, c]  # same seeds, paired
                d["paired_prob_lift"] = float(lift.mean())
                d["paired_prob_lift_ci95"] = boot_ci(lift)
                d["same_seed_pred_agree"] = float((pred == base[0].argmax(1)).mean())
            if base_rec is not None and rung != 0:
                r = by_key[(rung, lab, w)]
                assert list(r["seeds"]) == list(base_rec["seeds"])
                d["same_seed_note_jaccard"] = float(np.mean([jaccard(a, b) for a, b in zip(r["notes"], base_rec["notes"])]))
        res[name] = d
    return res, probs


def confusion(res_probs, rung, w) -> np.ndarray | None:
    cm = np.zeros((3, 3), int)
    for c in range(3):
        k = (rung, 3 + c, w)
        if k not in res_probs:
            return None
        pred = res_probs[k][0].argmax(1)
        for j in range(3):
            cm[c, j] = int((pred == j).sum())
    return cm


def fd_section(judge, real, recs, probs, dev) -> dict:
    ytr = np.array(real["train_y"])
    yte = np.array(real["test_y"])
    feats = {"music": {}, "judge": {}}
    ftr = np.stack([music_features(n) for n in real["raw_train"]])
    fte = np.stack([music_features(n) for n in real["raw_test"]])
    _, etr = predict(judge, rasters_of(real["raw_train"]), dev)
    _, ete = predict(judge, rasters_of(real["raw_test"]), dev)
    out = {}
    # Own generator: the real-vs-real reference subsets must not depend on how many sets were bootstrapped before.
    rng = np.random.default_rng(2026)
    for kind, tr, te in (("music", ftr, fte), ("judge", etr, ete)):
        proj = Projector(tr, 16)
        cols = {CLASSES[c]: proj(te[yte == c]) for c in range(3)}
        rows = {}
        for c in range(3):  # real reference: 64-clip subsets of real TRAIN windows (disjoint from test)
            idx = np.where(ytr == c)[0]
            vals = [{cn: frechet(proj(tr[rng.choice(idx, 64, replace=False)]), cv) for cn, cv in cols.items()}
                    for _ in range(20)]
            rows[f"real train {CLASSES[c]} (n=64, mean of 20)"] = {cn: float(np.mean([v[cn] for v in vals]))
                                                                  for cn in cols}
        for r in recs:
            x = np.stack([music_features(n) for n in r["notes"]]) if kind == "music" else probs[(r["rung"], r["label"], r["w"])][1]
            rows[f"rung{rn(r['rung'])} {r['label_name']} w{r['w']:g}"] = {cn: frechet(proj(x), cv) for cn, cv in cols.items()}
        out[kind] = {"pca_explained": proj.explained, "rows": rows}
    return out


def dc_section() -> dict:
    out = {}
    for p in sorted(resolve(f"{OUT}/dc").glob("*.pkl")):
        r = pickle.load(open(p, "rb"))
        mse, labels, y = r["mse"], list(r["labels"]), np.asarray(r["y"])
        m = mse.mean(1)  # mean over (t, eps) pairs -> [n, L]
        d = {"rung": r["rung"], "labels": r["label_names"], "n": int(len(y)), "pairs": int(mse.shape[1]),
             "seconds": r["seconds"]}
        if labels[:3] == list(xl.COMPOSER_LABELS):
            pred = m[:, :3].argmin(1)
            d.update(metrics(y, pred))
            bs = RNG.integers(0, len(y), (2000, len(y)))
            d["balanced_accuracy_ci95"] = [float(np.percentile(v, q)) for v in
                                           [[metrics(y[b], pred[b])["balanced_accuracy"] for b in bs]] for q in (2.5, 97.5)]
            true = m[np.arange(len(y)), y]
            other = (m[:, :3].sum(1) - true) / 2
            gap = true - other
            d["gap_true_minus_other"] = float(gap.mean())
            d["gap_true_minus_other_ci95"] = boot_ci(gap)
            d["gap_by_class"] = {CLASSES[c]: float(gap[y == c].mean()) for c in range(3)}
            if xl.MAESTRO in labels:
                gm = true - m[:, labels.index(xl.MAESTRO)]
                d["gap_true_minus_maestro"] = float(gm.mean())
                d["gap_true_minus_maestro_ci95"] = boot_ci(gm)
            tb = np.asarray(r["t"]) // 250
            per = mse[np.arange(len(y)), :, y] - (mse[:, :, :3].sum(2) - mse[np.arange(len(y)), :, y]) / 2
            d["gap_by_t_band"] = {f"{250*b}-{250*b+249}": float(per[tb == b].mean()) for b in range(4)}
        else:
            pred = np.array(labels)[m.argmin(1)]
            d["pred_counts"] = {xl.LABEL_NAMES[l]: int((pred == l).sum()) for l in labels}
            for j, l in enumerate(labels[1:], 1):
                g = m[:, 0] - m[:, j]
                d[f"gap_{xl.LABEL_NAMES[labels[0]]}_minus_{xl.LABEL_NAMES[l]}"] = float(g.mean())
                d[f"gap_{xl.LABEL_NAMES[labels[0]]}_minus_{xl.LABEL_NAMES[l]}_ci95"] = boot_ci(g)
        out[p.stem] = d
    return out


# --------------------------------------------------------------------------- plots
def plots(summary: dict, probs: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOTS.mkdir(parents=True, exist_ok=True)
    made = []
    rungs = sorted({k[0] for k in probs if k[0] > 0}, key=lambda r: ORDER.get(r, r))
    ws = sorted({k[2] for k in probs if k[0] > 0})
    if rungs:
        fig, axes = plt.subplots(len(rungs), len(ws), figsize=(3.4 * len(ws), 3.1 * len(rungs)), squeeze=False)
        for i, r in enumerate(rungs):
            for j, w in enumerate(ws):
                ax = axes[i, j]
                cm = confusion(probs, r, w)
                if cm is None:
                    ax.axis("off")
                    continue
                ax.imshow(cm / cm.sum(1, keepdims=True), vmin=0, vmax=1, cmap="Blues")
                for a in range(3):
                    for b in range(3):
                        ax.text(b, a, cm[a, b], ha="center", va="center", fontsize=9)
                ax.set_xticks(range(3), [c[:4] for c in CLASSES]); ax.set_yticks(range(3), [c[:4] for c in CLASSES])
                ax.set_title(f"rung {rn(r)}, w={w:g}", fontsize=9); ax.set_xlabel("judge"); ax.set_ylabel("requested")
        fig.tight_layout(); fig.savefig(PLOTS / "judge_confusion.png", dpi=130); plt.close(fig)
        made.append("judge_confusion.png")
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for r in rungs:
            xs, ys, lo, hi = [], [], [], []
            for w in ws:
                cm = confusion(probs, r, w)
                if cm is None:
                    continue
                k, n = int(np.trace(cm)), int(cm.sum())
                ci = wilson(k, n)
                xs.append(w); ys.append(k / n); lo.append(k / n - ci[0]); hi.append(ci[1] - k / n)
            ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3, label=f"rung {rn(r)}")
        ax.axhline(1 / 3, ls=":", c="gray", label="chance")
        jr = summary.get("judge_real", {})
        if "raw_test" in jr:
            ax.axhline(jr["raw_test"]["accuracy"], ls="--", c="k", label="judge on real test")
        if "recon_test" in jr:
            ax.axhline(jr["recon_test"]["accuracy"], ls="--", c="tab:red", label="judge on VAE-recon test")
        ax.set_xlabel("guidance w (composer vs Maestro)"); ax.set_ylabel("judge accuracy (requested composer)")
        ax.set_ylim(0, 1); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(PLOTS / "judge_acc_vs_w.png", dpi=130)
        plt.close(fig); made.append("judge_acc_vs_w.png")
    for kind, fd in summary.get("fd", {}).items():
        names = list(fd["rows"]); cols = CLASSES
        mat = np.array([[fd["rows"][n][c] for c in cols] for n in names])
        from matplotlib.colors import LogNorm
        fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(names) + 1.4))
        ax.imshow(mat, cmap="viridis_r", aspect="auto", norm=LogNorm(vmin=max(mat.min(), 1e-3), vmax=mat.max()))
        for a in range(len(names)):
            best = mat[a].argmin()
            for b in range(3):
                ax.text(b, a, f"{mat[a, b]:.1f}" + ("*" if b == best else ""), ha="center", va="center", fontsize=7,
                        color="w")
        ax.set_xticks(range(3), [f"real test\n{c}" for c in cols], fontsize=7); ax.set_yticks(range(len(names)), names, fontsize=7)
        ax.set_title(f"Frechet distance ({kind} features, PCA-16; log colour)\n* = row minimum", fontsize=8)
        fig.tight_layout(); fig.savefig(PLOTS / f"fd_{kind}.png", dpi=130); plt.close(fig); made.append(f"fd_{kind}.png")
    dc = {k: v for k, v in summary.get("dc", {}).items() if "gap_by_t_band" in v}
    if dc:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for k, v in dc.items():
            bands = list(v["gap_by_t_band"]); ax.plot(range(4), [v["gap_by_t_band"][b] for b in bands], marker="o", label=k)
        ax.axhline(0, c="gray", ls=":"); ax.set_xticks(range(4), bands); ax.set_xlabel("timestep band")
        ax.set_ylabel("eps-MSE(true) - eps-MSE(other composers)"); ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(PLOTS / "dc_gap_by_t.png", dpi=130); plt.close(fig); made.append("dc_gap_by_t.png")
    return made


# --------------------------------------------------------------------------- tables
def fmt_ci(ci) -> str:
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def fmt_e(ci) -> str:
    return f"[{ci[0]:+.1e}, {ci[1]:+.1e}]"


def tables_md(s: dict) -> str:
    L = []
    jr = s.get("judge_real")
    if jr:
        L += ["### Judge on real test clips (3-way, chance 33.3%)", "",
              "| Input | n | Balanced acc | Recall Schubert | Recall Beethoven | Recall Chopin |", "|---|---|---|---|---|---|"]
        for key, lab in (("raw_test", "Real MIDI (R1)"), ("recon_test", "VAE-reconstructed (R2)")):
            m = jr[key]
            rc = [f"{m['recall'][c]:.3f} {fmt_ci(m['recall_ci95'][c])}" for c in CLASSES]
            L.append(f"| {lab} | {m['n']} | **{m['balanced_accuracy']:.3f}** | " + " | ".join(rc) + " |")
        L.append("")
    g = s.get("gen")
    if g:
        L += ["### Judge on generated clips (64 seeds per set; paired lift vs rung-0 Maestro, same seeds)", "",
              "| Set | Mean notes | Judge acc (requested) | 95% CI | Paired P(requested) lift | 95% CI | Predicted mix S/B/C "
              "| Same judge call as rung 0 | Note overlap with rung 0 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for name, d in g.items():
            mix = "/".join(f"{d['pred_mix'][c]:.2f}" for c in CLASSES)
            notes = s.get("notes", {}).get(name, float("nan"))
            same = f"{d['same_seed_pred_agree']:.2f}" if "same_seed_pred_agree" in d else "–"
            jac = f"{d['same_seed_note_jaccard']:.2f}" if "same_seed_note_jaccard" in d else "–"
            if "judge_acc" in d:
                L.append(f"| {name} | {notes:.1f} | {d['judge_acc']:.3f} | {fmt_ci(d['judge_acc_ci95'])} | "
                         f"{d.get('paired_prob_lift', float('nan')):+.3f} | {fmt_ci(d.get('paired_prob_lift_ci95', [np.nan]*2))} | {mix} | {same} | {jac} |")
            else:
                L.append(f"| {name} | {notes:.1f} | – | – | – | – | {mix} | – | – |")
        L.append("")
    for kind, fd in s.get("fd", {}).items():
        L += [f"### Fréchet distance, {kind} features (PCA-16, {fd['pca_explained']:.0%} variance); lower = closer", "",
              "| Row set | vs real test Schubert | vs real test Beethoven | vs real test Chopin | Closest |", "|---|---|---|---|---|"]
        for n, row in fd["rows"].items():
            best = min(row, key=row.get)
            L.append(f"| {n} | " + " | ".join(f"{row[c]:.2f}" for c in CLASSES) + f" | {best} |")
        L.append("")
    dc = s.get("dc")
    if dc:
        L += ["### Diffusion model as its own classifier (300 real test windows, 12 shared (t, ε) pairs)", ""]
        for k, d in dc.items():
            if "balanced_accuracy" in d:
                L.append(f"- **{k}** (labels {d['labels']}): balanced accuracy **{d['balanced_accuracy']:.3f}** {fmt_ci(d['balanced_accuracy_ci95'])}, "
                         f"recall {', '.join(f'{c} {v:.2f}' for c, v in d['recall'].items())}; "
                         f"ε-MSE gap true − other composers {d['gap_true_minus_other']:+.2e} {fmt_e(d['gap_true_minus_other_ci95'])}"
                         + (f"; true − Maestro {d['gap_true_minus_maestro']:+.2e} {fmt_e(d['gap_true_minus_maestro_ci95'])}"
                            if "gap_true_minus_maestro" in d else "") + f"; confusion {d['confusion']}")
            else:
                L.append(f"- **{k}** (labels {d['labels']}): predictions {d['pred_counts']}; " +
                         "; ".join(f"{kk} {vv:+.2e}" for kk, vv in d.items() if kk.startswith("gap_") and not kk.endswith("ci95")))
        L.append("")
    return "\n".join(L)


def main(judge_name: str | None = None) -> dict:
    RES.mkdir(parents=True, exist_ok=True)
    dev = default_device()
    s: dict = {}
    real = load_real()
    recs = load_gen()
    s["notes"] = {f"rung{rn(r['rung'])}|{r['label_name']}|w{r['w']:g}": float(np.mean(r["n_notes"])) for r in recs}
    if real is not None:
        s["real_notes"] = {"raw_test": float(np.mean([len(n) for n in real["raw_test"]])),
                           "recon_test": float(np.mean([len(n) for n in real["recon_test"]]))}
    probs = {}
    jp = resolve(f"{OUT}/judge/judge_{judge_name}.pt") if judge_name else None
    if jp is not None and jp.exists() and real is not None:
        judge = load_judge(jp, dev)
        s["judge_name"] = judge_name
        s["judge_real"] = judge_section(judge, real, dev)
        if recs:
            s["gen"], probs = gen_section(judge, recs, dev)
            s["fd"] = fd_section(judge, real, recs, probs, dev)
    s["dc"] = dc_section()
    s["plots"] = plots(s, probs)
    (RES / "summary.json").write_text(json.dumps(s, indent=2, default=float))
    (RES / "tables.md").write_text(tables_md(s))
    return s


if __name__ == "__main__":
    import sys
    out = main(sys.argv[1] if len(sys.argv) > 1 else None)
    print((RES / "tables.md").read_text())
