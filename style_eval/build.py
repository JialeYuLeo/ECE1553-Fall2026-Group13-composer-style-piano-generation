"""Build the real-MAESTRO reference set and check how well the evaluator recognises
real composers before it is used on generated music.

    python -m style_eval.build --data-root . --out style_ref --embedder aria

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

from .clips import clip_midi
from .core import Reference, piece_vote
from .embedders import make_embedder
from .labels import LABELS, to_label


def embed_split(root, split, embedder, clip_seconds, max_clips, tmp, max_pieces=0):
    df = pd.read_csv(Path(root) / "data" / "processed" / f"{split}.csv", encoding="utf-8-sig")
    if max_pieces:
        df = df.groupby(df["composer"].map(to_label), group_keys=False).head(max_pieces)
    embs, labs, pieces, paths = [], [], [], []
    for i, row in enumerate(df.itertuples()):
        lab = to_label(row.composer)
        for c in clip_midi(Path(root) / row.midi_path, Path(tmp) / split, clip_seconds, max_clips,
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
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    embedder = make_embedder(a.embedder)

    with tempfile.TemporaryDirectory() as tmp:
        for split in ("train", "test"):
            f = out / f"emb_{split}.npz"
            if f.exists():
                print(f"{f} exists; reusing")
                continue
            e, l, pc, pa = embed_split(a.data_root, split, embedder, a.clip_seconds, a.max_clips,
                                       tmp, a.max_pieces)
            np.savez_compressed(f, emb=e, labels=l, pieces=pc, paths=pa,
                                embedder=a.embedder, clip_seconds=a.clip_seconds)
            print(f"{split}: {len(e)} clips from {len(set(pc))} pieces -> {f}")

    tr, te = np.load(out / "emb_train.npz"), np.load(out / "emb_test.npz")
    ref = Reference(tr["emb"], tr["labels"], tr["pieces"], LABELS)
    keep = np.isin(te["labels"], LABELS)
    e, y, pcs = te["emb"][keep], te["labels"][keep], te["pieces"][keep]
    prob = ref.probe_proba(e)
    pred = np.array(LABELS)[prob.argmax(1)]
    knn = np.array(LABELS)[ref.knn_share(e).argmax(1)]
    cen = np.array(LABELS)[ref.centroid_cos(e).argmax(1)]
    votes = piece_vote(prob, pcs)
    piece_true = {pc: lab for pc, lab in zip(pcs, y)}
    pv_pred = np.array([LABELS[int(v.argmax())] for v in votes.values()])
    pv_true = np.array([piece_true[k] for k in votes])
    rep = {
        "embedder": str(tr["embedder"]), "clip_seconds": float(tr["clip_seconds"]),
        "train_clips_by_label": {c: int((tr["labels"] == c).sum()) for c in LABELS},
        "test_clips_by_label": {c: int((y == c).sum()) for c in LABELS},
        "chance": 1 / len(LABELS),
        "clip_accuracy": {"probe": float((pred == y).mean()), "knn": float((knn == y).mean()),
                          "centroid": float((cen == y).mean())},
        "clip_balanced_accuracy_probe": float(balanced_accuracy_score(y, pred)),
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
