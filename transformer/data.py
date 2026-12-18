"""Reads the shared preprocessing output (data/processed/*.csv + remi/*.json, or a variant
folder from transformer/preprocess.py with the same layout) and serves
bar-aligned training chunks with composer labels.

Composer labels
  `composers` is the list of named composers (full MAESTRO names, matched after
  accent/case normalisation, so "Frederic Chopin" matches "Frédéric Chopin").
  Every other single- or multi-composer piece becomes OTHER (if `use_other`), except
  `holdout` composers, which are dropped entirely (kept unseen for later tests).
"""
from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DEFAULT_COMPOSERS = [
    "Johann Sebastian Bach",
    "Ludwig van Beethoven",
    "Frédéric Chopin",
    "Franz Schubert",
]
DEFAULT_HOLDOUT = ["Franz Liszt"]


def normalize(name: str) -> str:
    d = unicodedata.normalize("NFKD", name)
    return " ".join("".join(c for c in d if not unicodedata.combining(c)).casefold().split())


@dataclass
class LabelMap:
    names: list[str]          # index -> display name (OTHER last if used)

    @property
    def n_styles(self) -> int:
        return len(self.names)

    def to_dict(self) -> dict:
        return {"names": self.names}

    @classmethod
    def from_dict(cls, d: dict) -> "LabelMap":
        return cls(d["names"])

    def index(self, name: str) -> int:
        key = normalize(name)
        for i, n in enumerate(self.names):
            if normalize(n) == key or key in normalize(n).split():
                return i
        raise KeyError(f"{name!r} not in {self.names}")


def make_label_map(composers=None, use_other: bool = True) -> LabelMap:
    names = list(composers or DEFAULT_COMPOSERS)
    return LabelMap(names + (["OTHER"] if use_other else []))


def load_split(root: Path, split: str, labels: LabelMap, holdout=None,
               processed: str | Path = "data/processed") -> pd.DataFrame:
    """Manifest rows for one split with a `label` column; holdout/unlabelled rows removed.
    `processed` is the preprocessing output folder (relative to root): the shared
    data/processed, or a variant from transformer/preprocess.py."""
    df = pd.read_csv(Path(root) / processed / f"{split}.csv", encoding="utf-8-sig")
    df = df[df["remi_valid"].astype(str).str.lower().eq("true")].copy()
    hold = {normalize(h) for h in (holdout if holdout is not None else DEFAULT_HOLDOUT)}
    named = {normalize(n): i for i, n in enumerate(labels.names) if n != "OTHER"}
    other = labels.names.index("OTHER") if "OTHER" in labels.names else None

    def label(composer: str):
        key = normalize(composer)
        if key in hold or any(normalize(p) in hold for p in composer.split("/")):
            return None
        if key in named:
            return named[key]
        return other

    df["label"] = df["composer"].map(label)
    return df[df["label"].notna()].astype({"label": int}).reset_index(drop=True)


class ChunkSampler:
    """Holds every piece's token ids in memory (int16) and samples context-length chunks
    that start on a `Bar` token. Optionally balances composers so each label is drawn
    equally often (otherwise pieces are drawn in proportion to their length)."""

    def __init__(self, root, df: pd.DataFrame, seq_len: int, bar_id: int | None,
                 pad_id: int = 0, balance: bool = True, seed: int = 0):
        self.seq_len, self.pad_id = seq_len, pad_id
        self.rng = np.random.default_rng(seed)
        self.ids, self.starts, self.labels = [], [], []
        for row in df.itertuples():
            payload = json.loads((Path(root) / row.remi_path).read_text(encoding="utf-8"))
            ids = np.asarray(payload["ids"], dtype=np.int16)
            if len(ids) < 32:
                continue
            bars = np.flatnonzero(ids == bar_id) if bar_id is not None else np.array([], int)
            if len(bars) == 0:                               # e.g. BPE-encoded ids
                bars = np.arange(0, max(1, len(ids) - seq_len // 2), 16)
            self.ids.append(ids)
            self.starts.append(bars)
            self.labels.append(int(row.label))
        if not self.ids:
            raise ValueError("No pieces to sample from (check composers / split files).")
        self.labels = np.asarray(self.labels)
        lengths = np.asarray([len(x) for x in self.ids], dtype=float)
        w = lengths.copy()
        if balance:
            for lab in np.unique(self.labels):
                m = self.labels == lab
                w[m] = lengths[m] / lengths[m].sum()
        self.p = w / w.sum()

    def __len__(self):
        return len(self.ids)

    def total_tokens(self) -> int:
        return int(sum(len(x) for x in self.ids))

    def _chunk(self, i: int, rng) -> np.ndarray:
        ids, bars = self.ids[i], self.starts[i]
        start = int(bars[rng.integers(len(bars))])
        out = np.full(self.seq_len, self.pad_id, dtype=np.int64)
        piece = ids[start:start + self.seq_len]
        out[:len(piece)] = piece
        return out

    def batch(self, batch_size: int, rng=None) -> dict:
        rng = rng or self.rng
        idx = rng.choice(len(self.ids), size=batch_size, p=self.p)
        tokens = np.stack([self._chunk(i, rng) for i in idx])
        return {"tokens": torch.from_numpy(tokens),
                "style_id": torch.from_numpy(self.labels[idx].astype(np.int64))}

    def __iter__(self):
        raise TypeError("use batches(batch_size)")

    def batches(self, batch_size: int):
        while True:
            yield self.batch(batch_size)

    def fixed_batches(self, batch_size: int, n_batches: int, seed: int = 1234) -> list[dict]:
        """A deterministic evaluation set (same chunks every eval)."""
        rng = np.random.default_rng(seed)
        return [self.batch(batch_size, rng) for _ in range(n_batches)]

    def label_counts(self) -> dict:
        u, c = np.unique(self.labels, return_counts=True)
        return dict(zip(u.tolist(), c.tolist()))
