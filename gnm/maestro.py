"""Convert MAESTRO (via the team's shared manifests) to GnM events for fine-tuning.

    python -m gnm.maestro --data-root . --base-vocab dictionary.pkl --out gnm_maestro

Reads data/processed/{train,validation,test}.csv from the shared preprocessing (so it uses
the same pieces and official splits as every other model) and writes
    <out>/<split>/<label>/<sample_id>.pkl     GnM events (gnm/prepare.py conversion)
    <out>/dictionary.pkl                      released vocabulary + any new composer tokens
    <out>/labels.json                         label -> composer token, piece counts

Labels follow the team convention (the same as transformer/): Bach, Beethoven, Chopin,
Schubert, OTHER for every other or multi-composer piece; Liszt is held out entirely.
Composer tokens: Bach/Beethoven/Chopin reuse the released tokens; Schubert gets a new token
(its rows start as copies of Composer_None); OTHER uses Composer_None.

Sustain pedal (on by default; --no-sustain to disable): before conversion each note is
lengthened to where its sound actually stops under the sustain pedal (gnm/sustain.py).
GnM's own converter ignores the pedal, which makes performance MIDI sound clipped.

Caveat: MAESTRO is performance MIDI (rubato, no bar lines; files carry a nominal 120 BPM,
4/4). GnM's representation is score-like, so notes are snapped to a nominal 120 BPM 4/4
grid and velocity is dropped. Bars and beats are therefore not musical bars and beats.
"""
from __future__ import annotations

import argparse
import json
import pickle
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

import mido

from .prepare import midi_to_events
from .sustain import apply_sustain
from .vocab import Vocab, event_strings

DEFAULT_COMPOSERS = ["Johann Sebastian Bach", "Ludwig van Beethoven", "Frédéric Chopin",
                     "Franz Schubert"]
DEFAULT_HOLDOUT = ["Franz Liszt"]


def normalize(name: str) -> str:
    d = unicodedata.normalize("NFKD", name)
    return " ".join("".join(c for c in d if not unicodedata.combining(c)).casefold().split())


def label_for(composer: str, named: dict, holdout: set):
    if normalize(composer) in holdout or any(normalize(p) in holdout for p in composer.split("/")):
        return None
    return named.get(normalize(composer), "other")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-root", default=".", help="repo root with data/processed and data/raw")
    p.add_argument("--base-vocab", required=True, help="released dictionary.pkl")
    p.add_argument("--out", required=True)
    p.add_argument("--composers", nargs="+", default=DEFAULT_COMPOSERS)
    p.add_argument("--holdout", nargs="*", default=DEFAULT_HOLDOUT)
    p.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    p.add_argument("--max-pieces", type=int, default=0, help="debug: cap pieces per split")
    p.add_argument("--no-sustain", action="store_true",
                   help="don't apply the sustain pedal (GnM's converter as released)")
    a = p.parse_args(argv)

    root, out = Path(a.data_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    named = {normalize(c): c.split()[-1].lower() for c in a.composers}   # 'frederic chopin' -> 'chopin'
    holdout = {normalize(h) for h in a.holdout}
    base = Vocab(a.base_vocab)
    token_of = {lab: f"Composer_{lab.capitalize()}" for lab in named.values()}
    token_of["other"] = "Composer_None"
    new = [t for t in token_of.values() if t not in base.event2idx]
    vocab = base.save_extended(out / "dictionary.pkl", new)
    print(f"vocabulary {base.size} -> {vocab.size}; new tokens: {new or 'none'}")

    counts, skipped, unknown, pedal = Counter(), Counter(), Counter(), Counter()
    for split in a.splits:
        df = pd.read_csv(root / "data" / "processed" / f"{split}.csv", encoding="utf-8-sig")
        if a.max_pieces:
            df = df.head(a.max_pieces)
        for row in df.itertuples():
            lab = label_for(row.composer, named, holdout)
            if lab is None:
                skipped["holdout"] += 1
                continue
            try:
                mid = mido.MidiFile(str(root / row.midi_path))
                if not a.no_sustain:
                    mid, st = apply_sustain(mid)
                    pedal.update(st)
                events, bars = midi_to_events(mid, "None")
            except Exception as e:                          # unreadable file
                print(f"skip {row.midi_path}: {e}")
                events = None
            if events is None:
                skipped["conversion (pitch out of range or unreadable)"] += 1
                continue
            events[0] = {"name": "Composer", "value": token_of[lab].split("_", 1)[1]}
            missing = [t for t in event_strings(events) if t not in vocab.event2idx]
            if missing:
                unknown.update(missing)
                skipped["tokens not in vocabulary"] += 1
                continue
            d = out / split / lab
            d.mkdir(parents=True, exist_ok=True)
            with open(d / f"{row.sample_id}.pkl", "wb") as f:
                pickle.dump((events, bars), f)
            counts[(split, lab)] += 1
    table = {s: {lab: counts[(s, lab)] for lab in list(named.values()) + ["other"]} for s in a.splits}
    if pedal["notes"]:
        pedal["extended_fraction"] = round(pedal["extended"] / pedal["notes"], 3)
    info = {"token_of": token_of, "sustain_applied": not a.no_sustain,
            "sustain_stats": dict(pedal), "pieces": table, "skipped": dict(skipped),
            "unknown_tokens": dict(unknown.most_common(20))}
    (out / "labels.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
