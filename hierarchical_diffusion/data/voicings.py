"""Learn a vocabulary of left-hand voicings from the original performances."""

import numpy as np

from hierarchical_diffusion import settings
from hierarchical_diffusion.data.maestro import DURATIONS
from hierarchical_diffusion.data.windows import quantize
from hierarchical_diffusion.models.polyphony import sounding, voicing_context
from hierarchical_diffusion.settings import HOLD, OFF

VOCABULARY = 384


def extract(uid, offsets, duets):
    """Find up to two extra low notes per eighth, as offsets from the sounding bass."""
    with np.load(settings.CACHE / "performances" / f"{uid:04d}.npz") as data:
        notes, beats = data["notes"].astype(int), data["beats"].astype(int)
    voices = np.load(settings.CACHE / "voices" / f"{uid:04d}.npy")
    raw = np.stack([quantize(voices, len(beats), role) for role in range(2)])
    beat, pitch, position, length, _, _, residual = notes.T
    eighth = beat * 2 + (position + 12) // 24
    width = (beats[beat, 3] + 20) * 10
    duration = (DURATIONS[length] + residual - 32) * 2 / width
    order = eighth.argsort()
    eighth, pitch, duration = eighth[order], pitch[order], duration[order]
    out = np.zeros((len(offsets), 128, 3), dtype=np.int16)
    for i, (offset, duet) in enumerate(zip(offsets, duets)):
        source = raw[:, offset * 4 : offset * 4 + 256].copy()
        source[:, 0][source[:, 0] == HOLD] = OFF
        # Recover the transposition that was applied to the bass line.
        on = source[1] < OFF
        shift = (duet[1, on].astype(int) - source[1, on])[0]
        a, b = np.searchsorted(eighth, [offset * 2, offset * 2 + 128])
        loc, p = eighth[a:b] - 2 * offset, pitch[a:b]
        top, low = sounding(source)[:, ::2]
        relative = p - low[loc]
        moved = p + shift
        ok = (low[loc] < OFF) & (relative != 0) & (relative >= -12) & (relative <= 17)
        ok &= (top[loc] == OFF) | (p < top[loc])
        ok &= (moved >= 0) & (moved < 88) & (moved < sounding(duet[0])[::2][loc])
        # Skip attacks that the melody or bass line already contains.
        for k in (-1, 0, 1):
            j = (loc + k).clip(0, 127)
            ok &= (source[1, 2 * j] != p) & (source[0, 2 * j] != p) & (source[0, 2 * j + 1] != p)
        ix = np.flatnonzero(ok)
        if not len(ix):
            continue
        ix = ix[np.lexsort((p[ix], loc[ix]))]
        ix = ix[np.r_[True, (np.diff(loc[ix]) != 0) | (np.diff(p[ix]) != 0)]]
        # Keep the two lowest notes of each eighth.
        first = np.where(np.r_[True, np.diff(loc[ix]) != 0], np.arange(len(ix)), 0)
        rank = np.arange(len(ix)) - np.maximum.accumulate(first)
        ix, rank = ix[rank < 2], rank[rank < 2]
        out[i, loc[ix], rank] = relative[ix]
        lowest = ix[rank == 0]
        out[i, loc[lowest], 2] = np.rint(duration[a:b][lowest]).clip(1, 4)
    return out


def build():
    out = settings.CACHE / "voicings"
    out.mkdir(exist_ok=True, parents=True)
    for split in ("train", "validation"):
        with np.load(settings.CACHE / "windows" / f"{split}.npz") as data:
            ids, offsets, duet, labels = (data[k] for k in ("ids", "offsets", "duet", "labels"))
            chords = data["structure"][:, :, :2].reshape(-1, 32)
        voicings = np.empty((len(duet), 128, 3), dtype=np.int16)
        for uid in np.unique(ids):
            ix = np.where(ids == uid)[0]
            voicings[ix] = extract(uid, offsets[ix], duet[ix])
        if split == "train":
            rows, counts = np.unique(voicings.reshape(-1, 3), axis=0, return_counts=True)
            vocab = rows[counts.argsort()[::-1][:VOCABULARY]]
            assert not vocab[0].any()  # entry 0 adds nothing
            np.save(out / "vocab.npy", vocab)
        # Rare voicings outside the vocabulary become entry 0.
        table = np.zeros((30, 30, 5), int)
        table[tuple(vocab.T)] = np.arange(len(vocab))
        y = table[tuple(voicings.transpose(2, 0, 1))]
        np.savez(
            out / f"{split}.npz",
            x=voicing_context(duet, chords).astype("uint8"),
            y=y.astype("int16"),
            labels=labels,
            ids=ids,
        )
        print(
            split, len(duet), "windows,", f"{(y > 0).mean():.1%} of eighths add notes", flush=True
        )
