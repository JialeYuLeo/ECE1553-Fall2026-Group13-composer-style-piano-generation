"""Estimate a beat grid for each MAESTRO performance and express its notes relative to it."""

import csv
import json
import random
from concurrent.futures import ProcessPoolExecutor

import mido
import numpy as np

from hierarchical_diffusion import settings
from hierarchical_diffusion.settings import BEATS

# Durations use 128 logarithmic classes, in milliseconds.
DURATIONS = np.rint(10 * np.exp(np.arange(128) / 18)).astype(int)


def read_midi(path):
    """Return sorted (start ms, key, duration ms, velocity) rows."""
    mid = mido.MidiFile(path)
    # Control changes only advance the clock. Keeping them preserves the exact rounding of the
    # note times that the released weights were trained on.
    kinds = ("note_on", "note_off", "control_change", "set_tempo")
    events = []
    for track in mid.tracks:
        tick = 0
        for message in track:
            tick += message.time
            if message.type in kinds:
                events.append((tick, message))
    events.sort(key=lambda event: event[0])
    active, notes = {}, []
    scale, last, ms = 500 / mid.ticks_per_beat, 0, 0.0
    for tick, message in events:
        ms += (tick - last) * scale
        last = tick
        if message.type == "set_tempo":
            scale = message.tempo / (1000 * mid.ticks_per_beat)
        elif message.type != "control_change" and 21 <= message.note <= 108:
            key = message.note - 21
            if key in active:
                start, velocity = active.pop(key)
                notes.append((start, key, max(round(ms) - start, 1), velocity))
            if message.type == "note_on" and message.velocity:
                active[key] = round(ms), message.velocity
    return np.array(sorted(notes))


def track_beats(onsets):
    """Follow the beat with local onset autocorrelation. Uncertain regions use 500 ms."""
    start = int(onsets[0])
    x = np.bincount((onsets - start) // 10).astype(float)
    x = np.convolve(np.sqrt(x), [0.25, 0.6, 1.0, 0.6, 0.25])[2:-2]
    grid, confidence, period = [0], [], 50
    lag = np.arange(32, 77)
    while grid[-1] < len(x):
        t = grid[-1]
        if len(grid) % 8 == 1:
            y = x[max(0, t - 600) : t + 600]
            energy = y @ y
            correlation = np.correlate(y, y, "full")[len(y) - 1 :]
            score = np.pad(correlation, (0, 80))[lag] / max(energy, 1.0)
            j = np.argmax(score - 0.12 * np.abs(np.log(lag / period)))
            confident = energy > 12 and score[j] > 0.21
            period = int(lag[j]) if confident else 50
        step = t + period
        if confident and step < len(x):
            near = np.arange(max(t + 25, step - 5), min(len(x), step + 6))
            if len(near):
                step = int(near[np.argmax(x[near] - 0.13 * abs(near - step))])
        grid.append(step)
        confidence.append(confident)
    return np.array(grid) * 10 + start, np.array(confidence)


def encode(notes):
    """Return per-beat summaries, notes relative to the beat and the beat confidence."""
    time, key, duration, velocity = notes.T
    grid, confidence = track_beats(time)
    width = np.diff(grid)
    beat = np.searchsorted(grid, time, side="right") - 1
    position = np.minimum(np.rint((time - grid[beat]) / width[beat] * 48).astype(int), 47)
    shift = time - grid[beat] - np.rint(width[beat] * position / 48).astype(int)
    length = np.clip(np.rint(np.log(duration / 10) * 18).astype(int), 0, 127)
    residual = np.clip(duration - DURATIONS[length], -32, 32)
    rows = np.stack([beat, key, position, length, velocity - 1, shift + 12, residual + 32], 1)
    rows = rows[np.lexsort((time, key, beat))]
    # Attack count, lowest key, spread and beat length in 10 ms units above 200 ms.
    beats = np.zeros((len(width), 4), int)
    beats[:, 0] = np.bincount(beat, minlength=len(beats))
    beats[:, 1] = 88
    np.minimum.at(beats[:, 1], beat, key)
    np.maximum.at(beats[:, 2], beat, key)
    beats[:, 2] = np.maximum(beats[:, 2] - beats[:, 1], 0)
    beats[:, 3] = width // 10 - 20
    return dict(beats=beats.astype("int16"), notes=rows.astype("int32"), confidence=confidence)


def process(job):
    root, out, index, row = job
    path = out / f"{index:04d}.npz"
    if not path.is_file():
        tmp = path.with_suffix(".partial.npz")
        np.savez(tmp, **encode(read_midi(root / row["midi_filename"])))
        tmp.replace(path)
    with np.load(path) as data:
        return dict(
            id=index,
            split=row["split"],
            composer=row["canonical_composer"],
            title=row["canonical_title"],
            beats=len(data["beats"]),
        )


def build(workers=4):
    out = settings.CACHE / "performances"
    out.mkdir(exist_ok=True, parents=True)
    with (settings.RAW / "maestro-v3.0.0.csv").open(encoding="utf8") as file:
        rows = list(enumerate(csv.DictReader(file)))
    rng = random.Random(42)
    jobs = []
    # The official test split is never read.
    for split in ("validation", "train"):
        subset = [row for row in rows if row[1]["split"] == split]
        rng.shuffle(subset)
        jobs.extend((settings.RAW, out, *row) for row in subset)
    with ProcessPoolExecutor(workers) as pool:
        result = list(pool.map(process, jobs, chunksize=2))
    (settings.CACHE / "manifest.json").write_text(json.dumps(result, indent=1))
    print(len(result), "performances")


def manifest():
    """List the performances that are long enough to use."""
    rows = json.loads((settings.CACHE / "manifest.json").read_text())
    return [row for row in rows if row["beats"] >= 2 * BEATS]
