"""Strip performance features from generated MIDI, to test what the style evaluator responds to.

    python -m style_eval.perturb --manifest generated/tf_base/manifest.csv --guidance 3 \
        --out style_perf_test

The evaluator's embedder (Aria) was trained on real performances, so it may recognise a
composer partly by how the music is played (dynamics, rubato) rather than by the notes.
GnM output has neither (one velocity, notes on a grid), while REMI output from the
transformer keeps both. Re-scoring the same samples with those features removed shows how
much of a model's style accuracy comes from the notes alone.

For each variant this writes <out>/<run>[_g<G>]_<variant>/{midi/*.mid, manifest.csv}, where
<run> is the folder holding the input manifest. Each folder becomes one run in score.py.
  resaved          control: files re-written unchanged (checks the round trip itself)
  flatvel          every note at one velocity (default 64, what gnm/midi.py writes)
  snapped          note starts and ends snapped to a beat grid (--grid-div steps per
                   quarter note; 4 = 16ths, 12 = GnM's own resolution)
  flatvel_snapped  both
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pretty_midi

VARIANTS = ("resaved", "flatvel", "snapped", "flatvel_snapped")


def flat_velocity(pm: pretty_midi.PrettyMIDI, velocity: int) -> None:
    for inst in pm.instruments:
        for n in inst.notes:
            n.velocity = velocity


def snap_timing(pm: pretty_midi.PrettyMIDI, grid_div: int) -> None:
    """Snap note starts and ends to the nearest grid step in ticks, so the file's own
    tempo map defines the beat. A note never shrinks below one step."""
    step = pm.resolution / grid_div
    for inst in pm.instruments:
        for n in inst.notes:
            s = round(pm.time_to_tick(n.start) / step) * step
            e = max(round(pm.time_to_tick(n.end) / step) * step, s + step)
            n.start = pm.tick_to_time(int(round(s)))
            n.end = pm.tick_to_time(int(round(e)))


def apply(pm, variant: str, velocity: int, grid_div: int) -> None:
    if "flatvel" in variant:
        flat_velocity(pm, velocity)
    if "snapped" in variant:
        snap_timing(pm, grid_div)


def resolve(path: str, manifest: Path) -> Path:
    """midi_path as written, else relative to the manifest folder, else in its midi/ folder."""
    p = Path(path)
    for cand in (p, manifest.parent / p, manifest.parent / "midi" / p.name):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{path} (also looked next to {manifest})")


def check(paths: list[Path], grid_div: int) -> dict:
    """Distinct velocities and share of note starts on the grid, over all files. The grid
    share is NaN when a file's resolution can't represent the grid exactly."""
    vels, on, inexact = set(), [], False
    for p in paths:
        pm = pretty_midi.PrettyMIDI(str(p))
        if pm.resolution % grid_div:
            inexact = True
        step = pm.resolution / grid_div
        for inst in pm.instruments:
            for n in inst.notes:
                vels.add(n.velocity)
                r = pm.time_to_tick(n.start) % step
                on.append(min(r, step - r) < 1)
    on_grid = float(np.mean(on)) if on and not inexact else float("nan")
    return {"distinct_velocities": len(vels), "on_grid": on_grid, "inexact": inexact}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--manifest", required=True, help="manifest.csv with composer + midi_path")
    p.add_argument("--out", required=True, help="folder for the variant runs")
    p.add_argument("--guidance", type=float, help="keep only rows with this guidance")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    p.add_argument("--velocity", type=int, default=64)
    p.add_argument("--grid-div", type=int, default=4)
    a = p.parse_args(argv)

    manifest = Path(a.manifest)
    df = pd.read_csv(manifest, keep_default_na=False)   # keep the composer "None" as text
    run = manifest.parent.name
    if a.guidance is not None:
        if "guidance" not in df.columns:
            raise SystemExit(f"{manifest} has no guidance column")
        df = df[pd.to_numeric(df["guidance"], errors="coerce") == a.guidance]
        run = f"{run}_g{a.guidance:g}"
    if df.empty:
        raise SystemExit("no rows left after filtering")
    print(f"{len(df)} samples from {manifest}:", df["composer"].value_counts().to_dict())

    out_root = Path(a.out)
    written = []
    for variant in a.variants:
        name = f"{run}_{variant}"
        out = out_root / name
        (out / "midi").mkdir(parents=True, exist_ok=True)
        rows, paths = [], []
        for i, r in enumerate(df.itertuples()):
            sid = str(getattr(r, "sample_id", "") or Path(r.midi_path).stem or i)
            pm = pretty_midi.PrettyMIDI(str(resolve(r.midi_path, manifest)))
            apply(pm, variant, a.velocity, a.grid_div)
            dst = out / "midi" / f"{sid}.mid"
            pm.write(str(dst))
            paths.append(dst)
            rows.append({"composer": r.composer, "midi_path": str(dst), "model": name,
                         "guidance": getattr(r, "guidance", ""), "sample_id": sid,
                         "source_midi": r.midi_path})
        pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
        c = check(paths, a.grid_div)
        print(f"{name:40s} {len(rows):4d} files | velocities: {c['distinct_velocities']:3d} distinct"
              f" | starts on 1/{a.grid_div}-beat grid: {c['on_grid']:.0%}")
        if c["inexact"] and "snapped" in variant:
            print(f"  warning: some files have fewer ticks per beat than --grid-div {a.grid_div} needs;"
                  " snapping there is only approximate (use a divisor of the file resolution)")
        written.append(out / "manifest.csv")
    print("\n".join(str(w) for w in written))


if __name__ == "__main__":
    main()
