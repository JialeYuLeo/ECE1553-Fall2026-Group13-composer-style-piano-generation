"""Find windows that end at, or run through, a likely phrase ending."""

import numpy as np

from hierarchical_diffusion import settings
from hierarchical_diffusion.data.maestro import manifest
from hierarchical_diffusion.data.windows import SCALE, describe_all, load_lines
from hierarchical_diffusion.models.stages import PHRASES
from hierarchical_diffusion.settings import HOLD, OFF, STEPS

COLLECTIONS = (np.arange(12)[:, None] + SCALE) % 12


def estimate_key(count):
    cover = count[:, COLLECTIONS].sum(-1)
    key = (cover + 0.09 * count + 0.05 * np.roll(count, -7, axis=1)).argmax(1)
    return key, cover[np.arange(len(key)), key] / count.sum(1).clip(min=1)


def classify(passage, melody, bass, key, rest):
    """Return an index into PHRASES, or None when the ending is ambiguous."""
    last = max(melody[-1], bass[-1])
    if last > STEPS - 4:
        return PHRASES.index("continue")
    if abs(melody[-1] - bass[-1]) > 4 or rest < 5:
        return None
    upper, lower = passage[0, melody], passage[1, bass]
    root = (lower[-1] + 21 - key) % 12
    interval = (upper[-1] - lower[-1]) % 12
    older = np.flatnonzero((lower % 12 != lower[-1] % 12) & (bass >= bass[-1] - 16))
    if not len(older):
        return None
    approach = (lower[older[-1]] - lower[-1]) % 12
    if root in (0, 9) and approach == 7 and interval in (0, 7, 4 if root == 0 else 3):
        return PHRASES.index("full-major" if root == 0 else "full-minor")
    if root in (7, 4) and interval in (0, 4, 7) and approach in (5, 7, 10, 2, 8, 9):
        return PHRASES.index("half-major" if root == 7 else "half-minor")
    return None


def cut_windows(row):
    lines, beats, confidence = load_lines(row)
    n = len(beats)
    width = beats[:, 3].astype(float) + 20
    attack = lines < OFF
    hits = attack.any(0)
    # A window may end after an arrival followed by space, or in the middle of activity.
    end = np.arange(STEPS, n * 4 + 1, 4)
    gap = ~hits[end[:, None] - np.arange(1, 4)].any(1)
    landing = (attack[1, end - 8] | attack[1, end - 4]) & gap
    busy = ~gap & np.pad(hits, (0, 4))[end[:, None] + np.arange(4)].any(1)
    end = end[landing | (busy & ((end // 4) % 16 == 0))]
    if not len(end):
        return []
    start = end - STEPS
    window = start[:, None] // 4 + np.arange(64)
    length = width[window]
    ok = (confidence[window].mean(1) >= 0.72) & (length.std(1) <= 0.22 * length.mean(1))
    # Estimate the key from the first 14 bars only.
    cut = start + STEPS - 32
    pcs = np.zeros((len(hits) + 1, 12), dtype=np.int32)
    for line in lines:
        t = np.where(line < OFF)[0]
        pcs[t + 1, (line[t] + 21) % 12] += 1
    np.cumsum(pcs, 0, out=pcs)
    keys, fraction = estimate_key(pcs[cut] - pcs[start])
    ok &= fraction >= 0.78
    beyond = len(hits) + 8
    next_attack = np.where(hits, np.arange(len(hits)), beyond)[::-1]
    next_attack = np.minimum.accumulate(next_attack)[::-1]

    result, seen = [], set()
    for a, e, key in zip(start[ok], end[ok], keys[ok]):
        passage = lines[:, a:e].copy()
        passage[:, 0][passage[:, 0] == HOLD] = OFF
        melody, bass = [np.flatnonzero(line < OFF) for line in passage]
        if not (30 <= len(melody) <= 116 and 13 <= len(bass) <= 64):
            continue
        late = melody[-1] >= STEPS - 10 and bass[-1] >= STEPS - 12
        if not late or (melody >= STEPS - 32).sum() < 3:
            continue
        upper, lower = passage[0, melody], passage[1, bass]
        if abs(np.diff(upper)).mean() > 5.6 or np.median(upper) - np.median(lower) < 8:
            continue
        if ((passage[0].reshape(8, 32) < OFF).sum(1) < 2).any():
            continue
        rest = (next_attack[e] if e < len(hits) else beyond) - (a + max(melody[-1], bass[-1]))
        label = classify(passage, melody, bass, key, rest)
        if label is None:
            continue
        if PHRASES[label] != "continue":
            arrival = (a + melody[-1], a + bass[-1])
            if arrival in seen:
                continue
            seen.add(arrival)
        for line, center in zip(passage, [72, 48]):
            attacks = line < OFF
            early = line[: STEPS - 32]
            reference = early[early < OFF] + 21 - key
            if not len(reference):
                break
            line[attacks] += 12 * round((center - np.median(reference)) / 12) - key
            if np.any((line[attacks] < 0) | (line[attacks] >= OFF)):
                break
        else:
            result.append((passage, label, row["id"]))
    return result


def build():
    out = settings.CACHE / "phrases"
    out.mkdir(exist_ok=True, parents=True)
    rows = manifest()
    for split in ("validation", "train"):
        found = [w for row in rows if row["split"] == split for w in cut_windows(row)]
        duet, labels, ids = map(np.asarray, zip(*found))
        np.savez(
            out / f"{split}.npz",
            duet=duet.astype("uint8"),
            labels=labels,
            ids=ids,
            **describe_all(duet),
        )
        counts = dict(zip(PHRASES, np.bincount(labels, minlength=len(PHRASES)).tolist()))
        print(split, len(duet), "windows", counts, flush=True)
