"""Score generated samples for composer style against the real-MAESTRO reference.

    python -m style_eval.score --reference style_ref --manifest gen/a/manifest.csv gen/b/manifest.csv \
        --out style_report

Any manifest with `composer` and `midi_path` columns works (transformer, GnM, teammates);
midi_path may be absolute or relative to the manifest's folder (e.g. midi/x.mid);
`model` and `guidance` columns are used for grouping when present. Each sample is cut into
clips like the reference (a 16-bar sample is usually one or two clips) and averaged.

Writes <out>/samples.csv (one row per sample) and <out>/summary.csv (one row per
run x composer [x guidance], where a run is the folder holding the manifest) with:
  probe_acc     share of samples whose most likely composer is the requested one
  p_requested   mean probe probability of the requested composer
  knn_acc       same as probe_acc, using the 10 nearest real clips
  centroid_cos  mean cosine to the requested composer's centroid
  frechet       Fréchet distance to real clips of that composer, and real_frechet, the
                distance between real test and real train clips at the same n
  probe_acc_named, knn_acc_named
                for named composers only: the requested composer is the most likely of the
                four named ones (probe), or the most common among the 10 nearest clips of the
                named composers (kNN). "other" can't absorb a sample that looks unlike all
                real music, so unfamiliar output isn't counted as a wrong composer.
                Chance = 25%.

Samples are normalised with the reference's view (canonical.py: performance, notes or grid)
before they are embedded, so every model is judged in the same form as the real music.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .canonical import canonicalize
from .clips import clip_midi, resolve_midi
from .core import Reference, frechet
from .embedders import make_embedder
from .labels import LABELS, to_label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--reference", required=True, help="folder written by style_eval.build")
    p.add_argument("--manifest", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-clips", type=int, default=2, help="clips per generated sample")
    p.add_argument("--min-notes", type=int, default=10)
    p.add_argument("--min-frechet-n", type=int, default=20,
                   help="only report Fréchet distances with at least this many samples per group")
    a = p.parse_args(argv)
    ref_dir, out = Path(a.reference), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, te = np.load(ref_dir / "emb_train.npz"), np.load(ref_dir / "emb_test.npz")
    embedder = make_embedder(str(tr["embedder"]))
    clip_seconds = float(tr["clip_seconds"])
    view = str(tr["view"]) if "view" in tr else "performance"
    print(f"view: {view}")
    NAMED = [c for c in LABELS if c != "other"]
    ni = [LABELS.index(c) for c in NAMED]
    ref = Reference(tr["emb"], tr["labels"], tr["pieces"], LABELS)

    rows, embs = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for m in a.manifest:
            df = pd.read_csv(m, keep_default_na=False)   # keep the composer "None" as text
            for r in df.itertuples():
                lab = to_label(r.composer)
                if lab not in LABELS:
                    continue
                k = len(rows)
                src = resolve_midi(r.midi_path, m)
                try:
                    src = canonicalize(src, Path(tmp) / "canon" / f"{k}.mid", view)
                    clips = clip_midi(src, tmp, clip_seconds, a.max_clips,
                                      min_notes=a.min_notes, prefix=Path(r.midi_path).stem)
                except Exception as err:                      # unreadable file: skipped below
                    print(f"skip {src}: {err}")
                    clips = []
                if not clips:
                    rows.append({"manifest": m, "run": Path(m).parent.name,
                                 "sample_id": getattr(r, "sample_id", r.midi_path),
                                 "model": getattr(r, "model", Path(m).parent.name),
                                 "guidance": getattr(r, "guidance", np.nan),
                                 "requested": lab, "status": "too few notes"})
                    continue
                e = np.mean([embedder.embed(c) for c in clips], axis=0)
                prob = ref.probe_proba(e)[0]; knn = ref.knn_share(e)[0]; cen = ref.centroid_cos(e)[0]
                knn_n = ref.knn_share(e, only=NAMED)[0]
                i = LABELS.index(lab)
                rows.append({"manifest": m, "run": Path(m).parent.name,
                             "sample_id": getattr(r, "sample_id", r.midi_path),
                             "model": getattr(r, "model", Path(m).parent.name),
                             "guidance": getattr(r, "guidance", np.nan), "requested": lab,
                             "status": "ok", "predicted": LABELS[int(prob.argmax())],
                             "p_requested": float(prob[i]),
                             "knn_predicted": LABELS[int(knn.argmax())],
                             "predicted_named": NAMED[int(prob[ni].argmax())],
                             "knn_predicted_named": NAMED[int(knn_n[ni].argmax())],
                             "centroid_cos": float(cen[i]),
                             **{f"p_{c}": float(prob[j]) for j, c in enumerate(LABELS)}})
                embs.append((len(rows) - 1, e))
    S = pd.DataFrame(rows)
    S.to_csv(out / "samples.csv", index=False)
    E = {i: e for i, e in embs}

    # Group by run (the sample folder), not the model column: two runs can share a model name.
    S["guidance"] = pd.to_numeric(S["guidance"], errors="coerce")
    keys = ["run", "requested"] + (["guidance"] if S["guidance"].notna().any() else [])
    summary = []
    for k, g in S[S["status"] == "ok"].groupby(keys, dropna=False):
        k = k if isinstance(k, tuple) else (k,)
        rec = dict(zip(keys, k))
        lab = rec["requested"]
        ge = np.stack([E[i] for i in g.index])
        real = tr["emb"][tr["labels"] == lab]
        real_test = te["emb"][te["labels"] == lab]
        n = min(len(ge), len(real_test))
        rec.update({"n": len(g), "probe_acc": float((g["predicted"] == lab).mean()),
                    "p_requested": float(g["p_requested"].mean()),
                    "knn_acc": float((g["knn_predicted"] == lab).mean()),
                    "centroid_cos": float(g["centroid_cos"].mean())})
        if lab in NAMED:
            rec.update({"probe_acc_named": float((g["predicted_named"] == lab).mean()),
                        "knn_acc_named": float((g["knn_predicted_named"] == lab).mean())})
        if n >= a.min_frechet_n:
            rng = np.random.default_rng(0)
            rec["frechet"] = frechet(ge[rng.choice(len(ge), n, replace=False)], real)
            rec["real_frechet"] = frechet(real_test[rng.choice(len(real_test), n, replace=False)], real)
            rec["frechet_n"] = n
        summary.append(rec)
    Sm = pd.DataFrame(summary)
    Sm.insert(0, "view", view)
    Sm.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(Sm.round(3).to_string(index=False))
    skipped = (S["status"] != "ok").sum()
    if skipped:
        print(f"{skipped} samples skipped (fewer than {a.min_notes} notes)")


if __name__ == "__main__":
    main()
