"""Build this project's standard manifest from official GnM inference MIDI files."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


COMPOSERS = {
    "bach": "Bach",
    "beethoven": "Beethoven",
    "chopin": "Chopin",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi_dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    midi_dir = args.midi_dir.resolve()
    out = (args.out or midi_dir / "manifest.csv").resolve()
    rows = []
    for midi in sorted(midi_dir.rglob("*.mid")) + sorted(midi_dir.rglob("*.midi")):
        match = re.search(r"_([A-Za-z]+)$", midi.stem)
        composer = COMPOSERS.get(match.group(1).lower()) if match else None
        if composer is None:
            print(f"skip (unrecognized GnM composer filename): {midi.name}")
            continue
        rows.append({
            "composer": composer,
            "midi_path": str(midi),
            "model": "gnm_official",
            "sample_id": midi.stem,
        })
    if not rows:
        raise SystemExit(f"No recognized GnM MIDI files found under {midi_dir}")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
