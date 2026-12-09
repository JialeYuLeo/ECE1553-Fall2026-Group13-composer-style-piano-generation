"""GnM training data, following the released data loader.

* Each category (a folder of event .pkl files: pop / folk / classical for pre-training,
  one folder per composer for fine-tuning) is split by file with a fixed seed: the first
  97% of a shuffled list is train, the rest validation.
* Training draws a category uniformly, then a file, then a random bar-aligned segment of
  at most `seq_len` tokens. Segments that do not start at the beginning of the piece get
  the piece's composer and tempo tokens prepended, so every segment starts with them.
  BOS / EOS therefore appear only at the true start / end of a piece.
* Augmentation: transpose by a random -3..+3 semitones, re-drawn until all pitches stay
  inside 21..108.
* Validation uses the opening segment of every validation file.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from .vocab import find_event_dirs, load_event_file


def split_files(files, train_ratio=0.97, seed=42):
    files = sorted(files)
    random.Random(seed).shuffle(files)
    k = int(len(files) * train_ratio)
    return files[:k], files[k:]


class SegmentDataset:
    def __init__(self, root, vocab, seq_len=2400, split="train", categories=None,
                 augment=False, train_ratio=0.97, seed=42, from_start_only=False,
                 max_files_per_category=0):
        self.vocab, self.seq_len, self.augment = vocab, seq_len, augment
        self.from_start_only = from_start_only
        # If root has train/ and validation/ folders (e.g. MAESTRO's official split), use
        # them; otherwise split each category's files 97/3 as the released loader does.
        split_root = Path(root) / ("train" if split == "train" else "validation")
        presplit = (Path(root) / "train").is_dir() and (Path(root) / "validation").is_dir()
        found = find_event_dirs(split_root if presplit else root)
        if categories:
            wanted = [c.lower() for c in categories]
            missing = [c for c in wanted if c not in found]
            if missing:
                raise ValueError(f"categories {missing} not found under {root}; found {list(found)}")
            found = {c: found[c] for c in wanted}
        if not found:
            raise ValueError(f"No .pkl event files under {root}")
        self.files = {}
        for cat, files in found.items():
            if presplit:
                chosen = sorted(files)
            else:
                tr, va = split_files(files, train_ratio, seed)
                chosen = tr if split == "train" else va
            if max_files_per_category:
                chosen = chosen[:max_files_per_category]
            if chosen:
                self.files[cat] = chosen
        self.categories = list(self.files)
        self._cache = {}

    def counts(self):
        return {c: len(f) for c, f in self.files.items()}

    def _load(self, path):
        """Token ids (int16) and bar starts, converted once per file and kept in memory
        (65M tokens of pre-training data -> ~130 MB, vs several GB as strings)."""
        if path not in self._cache:
            tokens, bars = load_event_file(path)
            bars = list(bars)
            if not bars or bars[0] != 0:
                bars.insert(0, 0)
            self._cache[path] = (np.asarray(self.vocab.encode(tokens), dtype=np.int16), bars)
        return self._cache[path]

    def segment(self, path, rng: random.Random):
        ids, bars = self._load(path)
        n, L = len(ids), self.seq_len
        # Released logic: a start must leave at least ~half a window of music.
        valid = [i for i, b in enumerate(bars[:-1]) if b <= n - (L // 2 - 2)]
        si = 0 if self.from_start_only or not valid else rng.choice(valid)
        start, end = bars[si], None
        for cand in bars[si + 1:]:
            if cand - start + 2 <= L:
                end = cand
            else:
                break
        if end is None:
            end = n
        seg = ids[start:end + 1] if end != n - 1 else ids[start:end]
        if self.augment:
            p = self.vocab.pitch_of[seg]
            p = p[p >= 0]
            lo, hi = (int(p.min()), int(p.max())) if p.size else (60, 60)
            shift = rng.choice(range(-3, 4))
            while lo + shift < 21 or hi + shift > 108:
                shift = rng.choice(range(-3, 4))
            seg = self.vocab.shift_table[shift][seg]
        if start != 0:
            seg = np.concatenate([ids[:2], seg])        # composer, tempo
        return seg[:-1], seg[1:]

    def collate(self, pairs):
        L, pad = self.seq_len, self.vocab.pad_id
        inp = np.full((len(pairs), L), pad, dtype=np.int64)
        tgt = np.full((len(pairs), L), pad, dtype=np.int64)
        for i, (a, b) in enumerate(pairs):
            a, b = a[:L], b[:L]
            inp[i, :len(a)] = a
            tgt[i, :len(b)] = b
        return {"inp": torch.from_numpy(inp), "tgt": torch.from_numpy(tgt)}

    def train_batches(self, batch_size, seed=0):
        rng = random.Random(seed)
        while True:
            pairs = []
            for _ in range(batch_size):
                cat = rng.choice(self.categories)
                pairs.append(self.segment(rng.choice(self.files[cat]), rng))
            yield self.collate(pairs)

    def eval_batches(self, batch_size):
        rng = random.Random(0)
        paths = [p for c in self.categories for p in self.files[c]]
        for i in range(0, len(paths), batch_size):
            yield self.collate([self.segment(p, rng) for p in paths[i:i + batch_size]])
