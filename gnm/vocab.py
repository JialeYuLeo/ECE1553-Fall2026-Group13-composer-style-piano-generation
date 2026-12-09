"""The released GnM vocabulary (dictionary.pkl) and its event format.

dictionary.pkl holds (event2idx, idx2event) with keys like
    Composer_Bach | Composer_None | Tempo_120 | BOS_None | EOS_None | Bar_None |
    Time_Signature_3/4 | Beat_12 | Note_Pitch_60 | Note_Duration_480
PAD is not in the file; as in the released code it is appended as id len(event2idx).

Event files (*.pkl) hold (events, bar_indices), where events is a list of
{"name": ..., "value": ...} dicts and bar_indices are the positions of Bar events.
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

COMPOSERS = ["Bach", "Beethoven", "Chopin", "Mozart"]       # the paper's four


class Vocab:
    def __init__(self, path):
        with open(path, "rb") as f:
            e2i, i2e = pickle.load(f)
        self.event2idx = dict(e2i)
        self.idx2event = {int(k): v for k, v in dict(i2e).items()}
        if "PAD_None" not in self.event2idx:
            pad = len(self.event2idx)
            self.event2idx["PAD_None"] = pad
            self.idx2event[pad] = "PAD_None"
        self.pad_id = self.event2idx["PAD_None"]
        self.size = max(self.idx2event) + 1
        self.bar_id = self.event2idx["Bar_None"]
        self.bos_id = self.event2idx["BOS_None"]
        self.eos_id = self.event2idx["EOS_None"]
        self.beat_pos = {i: int(e.split("_")[1]) for i, e in self.idx2event.items()
                         if re.fullmatch(r"Beat_\d+", e)}
        # Id-level helpers for fast augmentation: pitch of each id (-1 if not a pitch) and,
        # per semitone shift in -3..3, an id -> transposed-id lookup table.
        import numpy as np
        self.pitch_of = np.full(self.size, -1, dtype=np.int16)
        for i, e in self.idx2event.items():
            if e.startswith("Note_Pitch_"):
                self.pitch_of[i] = int(e.rsplit("_", 1)[1])
        self.shift_table = {}
        for s in range(-3, 4):
            t = np.arange(self.size, dtype=np.int16)
            for i, p in enumerate(self.pitch_of):
                key = f"Note_Pitch_{p + s}"
                if p >= 0 and key in self.event2idx:
                    t[i] = self.event2idx[key]
            self.shift_table[s] = t

    def __len__(self):
        return self.size

    def composer_id(self, name: str) -> int:
        key = f"Composer_{name.capitalize() if name.lower() != 'none' else 'None'}"
        if key not in self.event2idx and name.lower() == "other":
            key = "Composer_None"          # MAESTRO 'other' label reuses the None token
        if key not in self.event2idx:
            have = sorted(k for k in self.event2idx if k.startswith("Composer_"))
            raise KeyError(f"{key} not in vocabulary; available: {have}")
        return self.event2idx[key]

    def save_extended(self, path, new_tokens):
        """Write a dictionary with PAD made explicit (keeping its released id) and
        `new_tokens` appended after it, so every released id keeps its meaning and a
        released checkpoint only needs extra rows at the end."""
        e2i = dict(self.event2idx)
        nxt = self.size
        for t in new_tokens:
            if t not in e2i:
                e2i[t] = nxt
                nxt += 1
        with open(path, "wb") as f:
            pickle.dump((e2i, {i: e for e, i in e2i.items()}), f)
        return Vocab(path)

    def encode(self, event_strings):
        return [self.event2idx[e] for e in event_strings]

    def decode(self, ids):
        return [self.idx2event[int(i)] for i in ids]


def event_strings(events) -> list[str]:
    return [f"{e['name']}_{e['value']}" for e in events]


def load_event_file(path):
    """Returns (event strings, bar_indices). Accepts both tuple orders seen in the
    released code ((events, bars) in the data loader, (bars, events) in one helper)."""
    with open(path, "rb") as f:
        a, b = pickle.load(f)
    events, bars = (a, b) if a and isinstance(a[0], dict) else (b, a)
    return event_strings(events), list(bars)


def find_event_dirs(root) -> dict[str, list[Path]]:
    """Category name -> sorted event files, for every directory under root that directly
    contains .pkl files (the released zips use one folder per genre/composer)."""
    out = {}
    for d in sorted({p.parent for p in Path(root).rglob("*.pkl")}):
        files = sorted(d.glob("*.pkl"))
        if files and d.name != "__MACOSX":
            out.setdefault(d.name.lower(), []).extend(files)
    return out
