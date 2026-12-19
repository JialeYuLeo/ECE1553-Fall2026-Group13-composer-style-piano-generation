"""Infer a melody and a bass line in each performance without score labels."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from hierarchical_diffusion import settings
from hierarchical_diffusion.data.maestro import manifest

REST = 7  # candidate slot that means "no new note"


def best_path(scores, pitches):
    """Choose one candidate or a rest per group with the Viterbi algorithm."""
    length, width = scores.shape
    parents = np.empty_like(pitches, dtype=np.int16)
    value = scores[0]
    indices = np.arange(width)
    for i in range(1, length):
        leaps = np.abs(pitches[i - 1, :, None] - pitches[i, None, :])
        cost = np.minimum(leaps * 0.115, 2.6)
        cost[-1, :] = 0.65
        cost[:, -1] = 0.65
        cost[-1, -1] = 0.23
        paths = value[:, None] - cost
        parents[i] = paths.argmax(axis=0)
        value = paths[parents[i], indices] + scores[i]
    path = np.empty(length, dtype=int)
    path[-1] = value.argmax()
    for i in range(length - 1, 0, -1):
        path[i - 1] = parents[i, path[i]]
    return path


def extract(groups, notes):
    """Return [group, role, (pitch, position, duration)] with -1 where a role has no attack."""
    length = len(groups)
    counts = groups[:, 0].astype(int)
    result = np.full((length, 2, 3), -1, dtype=np.int16)
    if not len(notes):
        return result
    i, pitch, position, duration, velocity = notes[:, :5].astype(int).T
    low = groups[i, 1]
    high = low + groups[i, 2]
    row = np.arange(length)
    for role in range(2):
        # Long, loud and on-beat notes near the top or bottom are likely to carry a line.
        salience = 0.45 * np.clip((duration - 38) / 25, -1, 1.5)
        salience = salience + 0.35 * np.clip((velocity - 53) / 24, -1, 1.5)
        salience += 0.25 * (position < 6)
        if role == 0:
            score = 1.45 + salience - 0.105 * (high - pitch) - 0.18 * np.maximum(39 - pitch, 0)
        else:
            score = 1.4 + salience - 0.115 * (pitch - low) - 0.19 * np.maximum(pitch - 38, 0)
            melody = result[i, 0, 0]
            score[(melody >= 0) & (pitch >= melody)] = -np.inf
        # Keep the seven best candidates per group.
        order = np.lexsort((-score, i))
        rank = np.arange(len(i)) - np.repeat(counts.cumsum() - counts, counts)
        chosen = rank < REST
        ix = order[chosen]
        candidate = np.zeros((length, 8), int)
        candidate[i[ix], rank[chosen]] = ix
        scores = np.full((length, 8), -np.inf)
        scores[i[ix], rank[chosen]] = score[ix]
        scores[:, -1] = 0.0
        path = best_path(scores, pitch[candidate])
        used = row[path != REST]
        result[used, role] = notes[candidate[used, path[used]], 1:4]
    return result


def separate(beats, notes):
    """Group attacks by quarter beat, then track both lines across the groups."""
    beat, _, position, _, _, shift, _ = notes.T
    width = (beats[beat, 3].astype(int) + 20) * 10
    phase = np.rint(width * position / 48).astype(int) + shift - 12
    quarter = np.clip(phase * 4 // width, 0, 3)
    keys, inverse, count = np.unique(beat * 4 + quarter, return_inverse=True, return_counts=True)
    grouped = notes.copy()
    grouped[:, 0] = inverse
    grouped[:, 2] = np.clip(position, 12 * quarter, 12 * quarter + 11)
    # Keep the register of the whole beat as context.
    groups = beats[keys // 4].copy()
    groups[:, 0] = count
    lines = extract(groups, grouped)
    return np.column_stack((keys, lines.reshape(len(keys), 6))).astype("int32")


def process(paths):
    source, target = paths
    with np.load(source) as data:
        np.save(target, separate(data["beats"], data["notes"]))


def build(workers=4):
    out = settings.CACHE / "voices"
    out.mkdir(parents=True, exist_ok=True)
    names = [f"{row['id']:04d}" for row in manifest()]
    jobs = [(settings.CACHE / "performances" / f"{n}.npz", out / f"{n}.npy") for n in names]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(process, jobs, chunksize=4))
    print(len(jobs), "performances separated into melody and bass")
