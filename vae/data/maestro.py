"""Read the official split and quantize MIDI to eight-beat grids."""

import csv
import hashlib
import json

import numpy as np

from vae.data import midi
from vae.runtime import atomic_npz
from vae.settings import LABELS, RAW

CSV = RAW / "maestro-v3.0.0.csv"


def partitions(*, exclude_shared_titles=False):
    with CSV.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    tables, families, seen = {}, {}, set()
    for split in ("train", "validation"):
        table, titles = {}, []
        for row in rows:
            composer = row["canonical_composer"]
            if row["split"] != split or "liszt" in midi.normalize(composer):
                continue
            name = row["midi_filename"]
            path = (RAW / name).resolve()
            if name in seen or not path.is_relative_to(RAW) or not path.is_file():
                raise ValueError("Duplicate, missing or invalid MAESTRO file " + name)
            seen.add(name)
            table[name] = midi.label_for(composer)
            titles.append(midi.normalize(composer + "|" + row["canonical_title"]))
        tables[split], families[split] = table, titles
    # Older runs filtered one train recording with a title also in validation.
    if exclude_shared_titles:
        held = set(families["validation"])
        pairs = list(zip(tables["train"], families["train"]))
        for name, title in pairs:
            if title in held:
                print("Exclude train title shared with validation", title, name)
                del tables["train"][name]
        families["train"] = [title for _, title in pairs if title not in held]
    result = []
    for part, table in tables.items():
        print(part, len(table), "recordings after exclusions", flush=True)
        result.append((part, table, families[part]))
    return result


def signature(part, table, families):
    # Fingerprint musical inputs by content, independent of machine and mtime.
    h = hashlib.sha256(b"maestro-8beats-stride4-cc64")
    h.update(json.dumps([part, list(table.items()), families]).encode())
    for name in table:
        h.update(hashlib.sha256((RAW / name).read_bytes()).digest())
    return h.hexdigest()


def sample_ids(record, n, seed):
    rng = np.random.default_rng(seed)
    ids = [
        int(rng.choice(np.flatnonzero(record == r))) for r in rng.permutation(np.unique(record))[:n]
    ]
    extra = np.setdiff1d(np.arange(len(record)), ids)
    ids.extend(rng.choice(extra, n - len(ids), replace=False).tolist())
    return np.asarray(ids, dtype=int)


def build(path, part, table):
    events, counts, offsets, pedal = [], [], [0], []
    for i, name in enumerate(table):
        notes, controls = midi.read_midi(RAW / name)
        ticks = midi.beat_grid(notes)
        states = midi.pedal_states(controls, ticks)
        edges = np.searchsorted(notes[:, 0], ticks)
        for k in range(0, len(ticks) - 32, 16):
            clip = midi.quantize(notes[edges[k] : edges[k + 32]], ticks[k : k + 33])
            events.append(clip)
            pedal.append(states[k : k + 32])
            counts.append(len(clip))
        offsets.append(len(counts))
        if (i + 1) % 100 == 0:
            print("MAESTRO grid", part, i + 1, "/", len(table), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_npz(
        path,
        events=np.concatenate(events),
        counts=np.asarray(counts, dtype=np.int32),
        offsets=offsets,
        pedal=np.stack(pedal),
    )


class Grid:
    """Store quantized notes once and index clips and longer windows by recording."""

    def __init__(self, part, table, families, path, sig):
        self.table, self.families, self.signature = table, np.array(families), sig
        with np.load(path, allow_pickle=False) as a:
            self.pedal = a["pedal"]
            self.x, counts, off = a["events"], a["counts"], a["offsets"]
        self.ptr = np.cumsum(np.r_[0, counts], dtype=np.int64)
        self.ids = np.flatnonzero(counts)
        self.record = np.repeat(np.arange(len(table)), np.diff(off))[self.ids]
        self.labels = np.array(list(table.values()))[self.record]
        self.lengths = counts[self.ids]
        # Use non-overlapping 8-beat blocks for the priors, keeping silent blocks.
        self.continuous = np.concatenate([np.arange(lo, hi, 2) for lo, hi in zip(off, off[1:])])
        ends = np.cumsum(np.r_[0, (np.diff(off) + 1) // 2])
        self.windows = np.array(
            [(i, j) for i, (a, b) in enumerate(zip(ends, ends[1:])) for j in range(a, b - 7, 4)],
            dtype=np.int64,
        ).T
        self.window_labels = np.array(list(table.values()))[self.windows[0]]
        hist = np.bincount(self.window_labels, minlength=len(LABELS))
        if not hist.all():
            raise ValueError("Missing composer windows")
        groups = np.repeat(np.arange(len(counts)), counts) * 32 + self.x[:, 0]
        largest = int(np.bincount(groups).max())
        if largest > 22:
            raise ValueError("Codec chord capacity exceeded")
        print(
            "MAESTRO",
            part,
            len(self),
            "blocks, max chord",
            largest,
            "windows",
            dict(zip(LABELS, hist.tolist())),
            flush=True,
        )

    def __len__(self):
        return len(self.lengths)

    def clips(self, ids):
        return [self.x[self.ptr[i] : self.ptr[i + 1]].astype(int) for i in self.ids[ids]]

    def fixed(self, n, seed):
        return sample_ids(self.record, n, seed)

    def timeline(self):
        return self.x, self.ptr, self.continuous, *self.windows


def raw_grids(cache, *, exclude_shared_titles=False):
    result = []
    for part, table, families in partitions(exclude_shared_titles=exclude_shared_titles):
        sig = signature(part, table, families)
        path = cache / f"{part}-{sig}.npz"
        if not path.is_file():
            build(path, part, table)
        result.append(Grid(part, table, families, path, sig))
    return result
