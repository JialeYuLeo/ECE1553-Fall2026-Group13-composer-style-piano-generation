"""Build the real-MAESTRO reference set and check how well the evaluator recognises
real composers before it is used on generated music.

    python -m style_eval.build --data-root . --out style_ref --embedder aria
    python -m style_eval.build --data-root . --out style_ref_notes --view notes   # format-neutral

--view (performance | notes | grid, see canonical.py) normalises every real clip before it is
embedded; score.py then normalises generated samples the same way, so models that write
MIDI differently (velocity, pedal, timing grid) are judged on equal terms.

Reads the shared manifests (data/processed/{train,test}.csv), labels pieces with the team
convention (bach / beethoven / chopin / schubert / other; Liszt kept separately), cuts each
performance into up to --max-clips clips of --clip-seconds, embeds them and writes
    <out>/emb_<split>.npz      embeddings, labels, piece ids, clip paths
    <out>/validation.json      evaluator accuracy on the TEST split (piece-disjoint from train)

Only `train` clips are used as the reference; `test` clips measure the evaluator itself.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from .canonical import VIEWS, canonicalize
from .clips import clip_midi
from .core import Reference, piece_vote
from .embedders import make_embedder
from .fmd import build_reference as build_fmd_reference
from .labels import LABELS, to_label


def embed_split(root, split, embedder, clip_seconds, max_clips, tmp, max_pieces=0, view="performance"):
    df = pd.read_csv(Path(root) / "data" / "processed" / f"{split}.csv", encoding="utf-8-sig")
    if max_pieces:
        df = df.groupby(df["composer"].map(to_label), group_keys=False).head(max_pieces)
    embs, labs, pieces, paths = [], [], [], []
    for i, row in enumerate(df.itertuples()):
        lab = to_label(row.composer)
        src = canonicalize(Path(root) / row.midi_path, Path(tmp) / "canon" / f"{row.sample_id}.mid", view)
        for c in clip_midi(src, Path(tmp) / split, clip_seconds, max_clips,
                           prefix=row.sample_id):
            embs.append(embedder.embed(c)); labs.append(lab)
            pieces.append(row.sample_id); paths.append(str(c))
        if (i + 1) % 50 == 0:
            print(f"  {split}: {i + 1}/{len(df)} pieces, {len(embs)} clips", flush=True)
    return np.stack(embs), np.array(labs), np.array(pieces), np.array(paths)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-root", default=".")
    p.add_argument("--out", required=True)
    p.add_argument("--embedder", choices=["aria", "features"], default="aria")
    p.add_argument("--clip-seconds", type=float, default=30.0)
    p.add_argument("--max-clips", type=int, default=8, help="clips per performance")
    p.add_argument("--max-pieces", type=int, default=0, help="debug: pieces per label per split")
    p.add_argument("--view", choices=VIEWS, default="performance",
                   help="normalise clips first (canonical.py); use a separate --out per view")
    p.add_argument("--fmd-reference", action="store_true",
                   help="also write persistent 30-second MAESTRO train/test MIDI clips for official FMD")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.fmd_reference:
        print("Writing official FMD MIDI reference clips (CLaMP 2 can use these folders directly).")
        build_fmd_reference(a.data_root, out / "fmd_reference", a.clip_seconds,
                            a.max_clips, a.view)
    embedder = make_embedder(a.embedder)

    with tempfile.TemporaryDirectory() as tmp:
        for split in ("train", "test"):
            f = out / f"emb_{split}.npz"
            if f.exists():
                cached = str(np.load(f).get("view", "performance"))
                if cached != a.view:
                    raise SystemExit(f"{f} was built with --view {cached}; use another --out for {a.view}")
                print(f"{f} exists; reusing")
                continue
            e, l, pc, pa = embed_split(a.data_root, split, embedder, a.clip_seconds, a.max_clips,
                                       tmp, a.max_pieces, a.view)
            np.savez_compressed(f, emb=e, labels=l, pieces=pc, paths=pa,
                                embedder=a.embedder, clip_seconds=a.clip_seconds, view=a.view)
            print(f"{split}: {len(e)} clips from {len(set(pc))} pieces -> {f}")

    tr, te = np.load(out / "emb_train.npz"), np.load(out / "emb_test.npz")
    ref = Reference(tr["emb"], tr["labels"], tr["pieces"], LABELS)
    keep = np.isin(te["labels"], LABELS)
    e, y, pcs = te["emb"][keep], te["labels"][keep], te["pieces"][keep]
    prob = ref.probe_proba(e)
    pred = np.array(LABELS)[prob.argmax(1)]
    knn = np.array(LABELS)[ref.knn_share(e).argmax(1)]
    cen = np.array(LABELS)[ref.centroid_cos(e).argmax(1)]
    NAMED = [c for c in LABELS if c != "other"]
    ni = [LABELS.index(c) for c in NAMED]
    named = np.isin(y, NAMED)
    pred_n = np.array(NAMED)[prob[:, ni].argmax(1)]
    knn_n = np.array(NAMED)[ref.knn_share(e, only=NAMED)[:, ni].argmax(1)]
    votes = piece_vote(prob, pcs)
    piece_true = {pc: lab for pc, lab in zip(pcs, y)}
    pv_pred = np.array([LABELS[int(v.argmax())] for v in votes.values()])
    pv_true = np.array([piece_true[k] for k in votes])
    rep = {
        "embedder": str(tr["embedder"]), "clip_seconds": float(tr["clip_seconds"]),
        "view": str(tr["view"]) if "view" in tr else "performance",
        "train_clips_by_label": {c: int((tr["labels"] == c).sum()) for c in LABELS},
        "test_clips_by_label": {c: int((y == c).sum()) for c in LABELS},
        "chance": 1 / len(LABELS),
        "clip_accuracy": {"probe": float((pred == y).mean()), "knn": float((knn == y).mean()),
                          "centroid": float((cen == y).mean())},
        "clip_balanced_accuracy_probe": float(balanced_accuracy_score(y, pred)),
        "named_clip_accuracy": {"probe": float((pred_n[named] == y[named]).mean()),
                                "knn": float((knn_n[named] == y[named]).mean()),
                                "note": "named-composer clips only, choosing among the 4 named composers"},
        "piece_vote_accuracy_probe": float((pv_pred == pv_true).mean()),
        "per_label_recall_probe": {c: float((pred[y == c] == c).mean()) if (y == c).any() else None
                                   for c in LABELS},
        "confusion_probe(rows=true, cols=pred)": {
            "labels": LABELS, "matrix": confusion_matrix(y, pred, labels=LABELS).tolist()},
    }
    (out / "validation.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
