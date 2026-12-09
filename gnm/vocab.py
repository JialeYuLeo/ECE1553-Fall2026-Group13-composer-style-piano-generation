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

    def __len__(self):
        return self.size

    def composer_id(self, name: str) -> int:
        key = f"Composer_{name.capitalize() if name.lower() != 'none' else 'None'}"
        if key not in self.event2idx:
            have = sorted(k for k in self.event2idx if k.startswith("Composer_"))
            raise KeyError(f"{key} not in vocabulary; available: {have}")
        return self.event2idx[key]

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
