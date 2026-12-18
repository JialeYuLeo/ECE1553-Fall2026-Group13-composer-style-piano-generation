"""Express every window with codebook entries. These codes are the planner's training data."""

import numpy as np

from hierarchical_diffusion import settings
from hierarchical_diffusion.codebook import LOWER, PROGRESSIONS, UPPER, attack_steps
from hierarchical_diffusion.settings import OFF


def encode_rhythm(line, words):
    """Choose the closest rhythm with the same number of attacks in every bar."""
    onset = line.reshape(-1, 16) < OFF
    counts = onset.sum(1)
    codes = np.zeros(len(onset), int)
    for n in np.unique(counts[counts > 0]):
        rows = np.flatnonzero(counts == n)
        ids = np.array([i for i, word in enumerate(words) if len(word) == n])
        if not len(ids):
            raise ValueError(f"The codebook has no rhythm with {n} attacks")
        options = np.array([attack_steps(words[j]) for j in ids])
        position = np.where(onset[rows])[1].reshape(-1, n)
        codes[rows] = ids[np.abs(position[:, None, :] - options).sum(-1).argmin(-1)]
    return codes.reshape(-1, 16)


def encode_chords(structure):
    """Choose the progression with the fewest different half-bar chords."""
    book = np.array(PROGRESSIONS)
    keys, inverse = np.unique(structure[:, :, :2].reshape(-1, 4), axis=0, return_inverse=True)
    distance = (keys[:, None, :] != book).sum(-1)
    return distance.argmin(-1)[inverse.ravel()].reshape(-1, 8)


def build():
    out = settings.CACHE / "plans"
    out.mkdir(exist_ok=True, parents=True)
    for split in ("train", "validation"):
        with np.load(settings.CACHE / "windows" / f"{split}.npz") as data:
            duet, structure = data["duet"], data["structure"]
            labels, ids = data["labels"], data["ids"]
        upper = encode_rhythm(duet[:, 0], UPPER)
        lower = encode_rhythm(duet[:, 1], LOWER)
        fields = [
            encode_chords(structure),
            upper[:, ::2],
            lower[:, ::2],
            upper[:, 1::2],
            lower[:, 1::2],
        ]
        attacks = (duet[:, 0] < OFF).sum(1)
        if split == "train":
            # Sparse, medium and busy are terciles of the training set.
            cuts = np.quantile(attacks, [1 / 3, 2 / 3]).astype(int)
        np.savez(
            out / f"{split}.npz",
            tokens=np.stack(fields, -1),
            density=np.digitize(attacks, cuts) + 1,
            labels=labels,
            ids=ids,
        )
        print(split, len(upper), "windows as codebook plans", flush=True)
