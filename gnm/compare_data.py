"""How similar are two GnM event datasets? E.g. converted MAESTRO vs GnM's own fine-tuning data.

    python -m gnm.compare_data --a <events root A> --b <events root B> --names MAESTRO GnM \
        [--max-files 200] [--out compare.csv]

Both roots are folders of category folders of .pkl event files (a root with train/ and
validation/ uses train/). Up to --max-files files per dataset are sampled, spread over its
categories. All timing is in beats (GnM's grid: 12 steps per quarter note).

Statistics, one row each:
  notes per bar, tokens per bar ................ density (how much context a window holds)
  notes per onset (chord size), single-note share  texture
  onsets on the 8th / 16th / triplet grid ...... how "notated" the rhythm is; performance
                                                 timing snapped to a grid lands off-grid
  onsets 1 grid step after another ............. smeared chords: notes of one chord played
                                                 a few ms apart become neighbouring steps
  duration (median, share >= 1 beat, at bar cap)  articulation and the one-bar cap
  coverage ..................................... share of time with something sounding
  polyphony .................................... notes sounding at once, on average
  pitch mean / spread .......................... register
  time signatures, global tempo classes ........ metadata the model is conditioned on
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .vocab import find_event_dirs, load_event_file


def bar_ticks(ts: str) -> int:
    n, d = (int(x) for x in ts.split("/"))
    return int(n * 480 * 4 / d)


def grid_step(ts: str) -> int:
    """Ticks per GnM beat-grid step: 40 (12 per quarter), or 40 in x/8 too (6 per eighth)."""
    return 40


def piece_stats(tokens):
    notes, onsets, bars = [], [], []
    ts, bar_start, tick, beat = "4/4", None, 0, 0
    tempo = next((t.split("_")[1] for t in tokens[:3] if t.startswith("Tempo_")), None)
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "Bar_None":
            if bar_start is not None:
                tick = bar_start + bar_ticks(ts)
            bar_start = tick
            bars.append({"ts": None, "notes": 0, "tokens": 0})
        elif t.startswith("Time_Signature_") and bars:
            ts = t.split("_", 2)[2]
            bars[-1]["ts"] = ts
        elif t.startswith("Beat_") and bar_start is not None:
            beat = int(t.split("_")[1])
        elif t.startswith("Note_Pitch_") and bar_start is not None:
            p = int(t.rsplit("_", 1)[1])
            d = 40
            if i + 1 < len(tokens) and tokens[i + 1].startswith("Note_Duration_"):
                d = int(tokens[i + 1].rsplit("_", 1)[1])
            on = bar_start + beat * grid_step(ts)
            notes.append((on, d, p, beat, ts))
            bars[-1]["notes"] += 1
        if bars:
            bars[-1]["tokens"] += 1
        i += 1
    return notes, bars, tempo


def dataset_stats(files):
    notes_per_bar, tok_per_bar, chord, single, off8, off16, trip, smear = [], [], [], [], [], [], [], []
    dur, long_, capped, cov, poly, pitch, ts_c, tempo_c = [], [], [], [], [], [], Counter(), Counter()
    for f in files:
        tokens, _ = load_event_file(f)
        notes, bars, tempo = piece_stats(tokens)
        if not notes:
            continue
        tempo_c[tempo] += 1
        for b in bars:
            notes_per_bar.append(b["notes"]); tok_per_bar.append(b["tokens"])
            if b["ts"]:
                ts_c[b["ts"]] += 1
        ons = Counter(n[0] for n in notes)
        sizes = list(ons.values())
        chord += sizes; single.append(np.mean(np.array(sizes) == 1))
        beats = np.array([n[3] for n in notes])
        off8.append(np.mean(beats % 6 == 0)); off16.append(np.mean(beats % 3 == 0))
        trip.append(np.mean(beats % 4 == 0))
        u = np.array(sorted(ons))
        smear.append(np.mean(np.diff(u) == 40) if len(u) > 1 else 0.0)
        d = np.array([n[1] for n in notes]); cap = np.array([bar_ticks(n[4]) for n in notes])
        dur += list(d / 480); long_.append(np.mean(d >= 480)); capped.append(np.mean(d >= cap))
        start, end = min(n[0] for n in notes), max(n[0] + n[1] for n in notes)
        grid = np.zeros((end - start) // 40 + 1, dtype=np.int32)
        for on, dd, *_ in notes:
            grid[(on - start) // 40:(on - start + dd) // 40] += 1
        cov.append(np.mean(grid > 0)); poly.append(grid[grid > 0].mean() if (grid > 0).any() else 0)
        pitch += [n[2] for n in notes]
    pct = lambda x: f"{100 * np.mean(x):.1f}%"
    top = lambda c: ", ".join(f"{k} {100 * v / max(1, sum(c.values())):.0f}%" for k, v in c.most_common(4))
    return {
        "pieces": len(files),
        "notes per bar (median)": f"{np.median(notes_per_bar):.1f}",
        "tokens per bar (median)": f"{np.median(tok_per_bar):.0f}",
        "notes per onset (mean)": f"{np.mean(chord):.2f}",
        "single-note onsets": pct(single),
        "onsets on 8th-note grid": pct(off8),
        "onsets on 16th-note grid": pct(off16),
        "onsets on triplet-8th grid": pct(trip),
        "onsets 1 grid step after another": pct(smear),
        "duration, median (beats)": f"{np.median(dur):.2f}",
        "durations >= 1 beat": pct(long_),
        "durations at the 1-bar cap": pct(capped),
        "coverage (time sounding)": pct(cov),
        "polyphony when sounding": f"{np.mean(poly):.2f}",
        "pitch mean / spread": f"{np.mean(pitch):.1f} / {np.std(pitch):.1f}",
        "time signatures (bars)": top(ts_c),
        "global tempo class (pieces)": top(tempo_c),
    }


def sample_files(root, max_files, seed=0):
    root = Path(root)
    if (root / "train").is_dir():
        root = root / "train"
    cats = find_event_dirs(root)
    rng = random.Random(seed)
    per = max(1, max_files // max(1, len(cats)))
    out = []
    for c, fs in sorted(cats.items()):
        fs = list(fs); rng.shuffle(fs); out += fs[:per]
    return out, {c: len(f) for c, f in cats.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--a", required=True); p.add_argument("--b", required=True)
    p.add_argument("--names", nargs=2, default=["A", "B"])
    p.add_argument("--max-files", type=int, default=200)
    p.add_argument("--out")
    a = p.parse_args(argv)
    cols = {}
    for name, root in zip(a.names, (a.a, a.b)):
        files, cats = sample_files(root, a.max_files)
        print(f"{name}: {len(files)} files sampled from {cats}")
        cols[name] = dataset_stats(files)
    df = pd.DataFrame(cols)
    with pd.option_context("display.max_colwidth", 60, "display.width", 160):
        print(df.to_string())
    if a.out:
        df.to_csv(a.out)


if __name__ == "__main__":
    main()
