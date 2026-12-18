"""Cut 16-bar melody and bass windows and derive their structure and skeleton."""

import numpy as np

from hierarchical_diffusion import settings
from hierarchical_diffusion.data.maestro import manifest
from hierarchical_diffusion.settings import BEATS, CREDIT, HOLD, OFF, PLAN, SKELETON, STEPS

# Pitch classes relative to the inferred major key, which also covers its relative minor.
SCALE = np.array([0, 2, 4, 5, 7, 9, 11])
TRIADS = SCALE[(np.arange(7)[:, None] + [0, 2, 4]) % 7]


def quantize(voices, beats, role):
    """Put one line on the sixteenth-note grid. The bass (role 1) only attacks on beats."""
    column = 1 + role * 3
    v = voices[voices[:, column] >= 0].astype(int)
    line = np.full(beats * 4, OFF, int)
    if not len(v):
        return line
    exact = 4 * (v[:, 0] // 4) + v[:, column + 1] / 12
    unit = 4 if role else 1
    step = np.floor(exact / unit + 0.5).astype(int) * unit
    merit = v[:, column + 2] / 18 - 0.5 * abs(exact - step)
    order = np.lexsort((-merit, step))
    ix = order[np.r_[True, np.diff(step[order]) != 0]]
    ix = ix[step[ix] < len(line)]
    if not role and len(ix):
        # Between adjacent sixteenths, prefer the sustained note over a short ornament.
        close = np.diff(step[ix]) == 1
        weaker = merit[ix[1:]] < merit[ix[:-1]]
        ix = ix[~(np.r_[False, close & weaker] | np.r_[close & ~weaker, False])]
    if not len(ix):
        return line
    line[step[ix]] = v[ix, column]
    # Hold each note until the next one, but release it after a long gap.
    last = np.maximum.accumulate(np.where(line < OFF, np.arange(len(line)), -100))
    held = (line == OFF) & (np.arange(len(line)) - last < (8 if role else 6))
    line[held] = HOLD
    line[1:][(line[1:] == OFF) & (line[:-1] == OFF)] = HOLD
    return line


def load_lines(row):
    """Return the quantized melody and bass with beat summaries and confidence."""
    name = f"{row['id']:04d}"
    with np.load(settings.CACHE / "performances" / f"{name}.npz") as data:
        beats, confidence = data["beats"].astype(int), data["confidence"]
    voices = np.load(settings.CACHE / "voices" / f"{name}.npy")
    lines = np.stack([quantize(voices, len(beats), role) for role in range(2)])
    return lines, beats, confidence


def cut_windows(row):
    """Select steady, singable windows and transpose them to C major or A minor."""
    lines, beats, confidence = load_lines(row)
    n = len(beats)
    if n < BEATS:
        return []
    # Estimate the downbeat from melody and bass attacks.
    accent = (lines[0, ::4] < OFF) * 1.0 + (lines[1, ::4] < OFF) * 1.4 + 0.1 * beats[:, 0]
    result = []
    for offset in range(0, n - BEATS - 2, 16):
        phase = accent[offset : offset + BEATS].reshape(-1, 4).mean(0).argmax()
        a = offset + int(phase)
        width = beats[a : a + BEATS, 3] + 20
        steady = width.std() / width.mean() <= 0.16
        if confidence[a : a + BEATS].mean() < 0.8 or not steady:
            continue
        z = lines[:, 4 * a : 4 * (a + BEATS)].copy()
        z[:, 0][z[:, 0] == HOLD] = OFF
        melody, bass = [line[line < OFF] for line in z]
        if not (38 <= len(melody) <= 104 and 16 <= len(bass) <= 64):
            continue
        if np.mean(abs(np.diff(melody))) > 4.8 or np.median(melody) - np.median(bass) < 8:
            continue
        if ((z[0].reshape(8, 32) < OFF).sum(1) < 2).any():
            continue
        pc = np.bincount((np.r_[melody, bass] + 21) % 12, minlength=12)
        cover = pc[(SCALE[None, :] + np.arange(12)[:, None]) % 12].sum(1)
        tonic = int((cover + 0.09 * pc + 0.05 * np.roll(pc, -7)).argmax())
        if cover[tonic] / pc.sum() < 0.82:
            continue
        # Move each line by whole octaves into a common register.
        for role, target in enumerate([72, 48]):
            attack = z[role] < OFF
            pitch = z[role, attack] + 21 - tonic
            pitch += 12 * round((target - np.median(pitch)) / 12)
            if pitch.min() < 21 or pitch.max() > 108:
                break
            z[role, attack] = pitch - 21
        else:
            result.append((z, row["id"], a, CREDIT.get(row["composer"], 5)))
    return result


def describe(duet):
    """Derive the 16 bar plans and 32 half-bar anchors that the first two stages learn."""
    melody = duet[0]
    step = np.arange(STEPS)
    accent = np.array([2.0, 0.0, 0.8, 0.0, 1.0, 0.0, 0.8, 0.0])

    # The anchor is the most prominent melody note of each half bar.
    following = np.minimum.accumulate(np.where(melody != HOLD, step, STEPS)[::-1])[::-1]
    span = np.r_[following[1:], STEPS] - step
    attack = np.maximum.accumulate(np.where(melody < OFF, step, 0))
    before = melody[np.r_[0, attack[:-1]]]
    after = melody[np.minimum(step + span, STEPS - 1)]
    turn = ((melody > before) & (melody > after)) | ((melody < before) & (melody < after))
    turn &= (before < OFF) & (after < OFF)
    score = accent[step % 8] + 0.55 * span.clip(1, 6) + turn * 0.9
    position = np.where(melody < OFF, score, -1.0).reshape(-1, 8).argmax(1)
    pitch = np.minimum(melody[np.arange(0, STEPS, 8) + position], OFF)
    skeleton = np.stack((pitch, position), 1)

    # Match accented pitch classes in each half bar with the seven triads.
    weights = np.zeros((STEPS // 8, 12))
    for role, line in enumerate(duet):
        on = np.where(line < OFF)[0]
        np.add.at(weights, (on // 8, (line[on] + 21) % 12), 1 + accent[on % 8] * 0.5 + 0.5 * role)
    harmony = weights[:, TRIADS].sum(2) + 0.24 * weights[:, SCALE]
    harmony[:, 0] += 0.02
    chord = harmony.argmax(1).reshape(-1, 2)

    contour = (np.sign(pitch[1::2] - pitch[::2]) + 1).astype(int)
    contour[(pitch.reshape(-1, 2) == OFF).any(1)] = 1
    attacks = melody.reshape(-1, 16) < OFF
    count = attacks.sum(1)
    ending = (~attacks[:, 13:].any(1) & (count > 0)).astype(int)

    # Link each bar to an earlier one with similar rhythm and contour.
    match = (attacks[:, None, :] & attacks[None, :, :]).sum(-1)
    similarity = 2 * match / np.maximum(1, count[:, None] + count[None, :])
    similarity -= 0.2 * (contour[:, None] != contour[None, :])
    similarity[np.triu_indices(len(count))] = -1
    earlier = np.arange(len(count)) - similarity.argmax(1)
    link = np.where(similarity.max(1) >= 0.76, earlier, 0)
    density = np.digitize(count, [4, 5, 7])
    return np.column_stack((chord, contour, density, ending, link)), skeleton


def describe_all(duets):
    structure, skeleton = map(np.asarray, zip(*(describe(duet) for duet in duets)))
    for x, limits in [(structure, PLAN), (skeleton, SKELETON)]:
        assert x.min() >= 0 and (x < limits).all()
    return dict(structure=structure.astype("uint8"), skeleton=skeleton.astype("uint8"))


def build():
    out = settings.CACHE / "windows"
    out.mkdir(exist_ok=True, parents=True)
    rows = manifest()
    for split in ("validation", "train"):
        found = [w for row in rows if row["split"] == split for w in cut_windows(row)]
        duet, ids, offsets, labels = map(np.asarray, zip(*found))
        np.savez(
            out / f"{split}.npz",
            duet=duet.astype("uint8"),
            ids=ids,
            offsets=offsets,
            labels=labels,
            **describe_all(duet),
        )
        print(split, len(duet), "windows from", len(set(ids)), "performances", flush=True)
