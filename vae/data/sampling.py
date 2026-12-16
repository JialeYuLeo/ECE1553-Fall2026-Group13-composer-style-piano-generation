"""Balance training windows and summarize note counts by composer."""

import numpy as np

from vae.settings import LABELS


class FamilySampler:
    """Equal mass per label, family within label, recording within family, then clip."""

    def __init__(self, bank, families, seed):
        self.seed = seed
        rec, labels = bank.record, bank.labels
        works, idx = np.unique(families, return_inverse=True)
        counts = np.bincount(rec, minlength=len(families))
        files = np.bincount(idx[counts > 0], minlength=len(works))
        groups = idx[rec]
        per_label = np.array([len(np.unique(groups[labels == k])) for k in range(len(LABELS))])
        weight = 1.0 / (per_label[labels] * files[groups] * counts[rec])
        self.cdf = weight.cumsum()
        self.cdf /= self.cdf[-1]

    def draw(self, step, size):
        rng = np.random.default_rng([self.seed, step])
        return np.searchsorted(self.cdf, rng.random(size), side="right")


def raw_counts(bank):
    """Exact attack counts in the first 240 positions of every 256-cell window."""
    x, ptr, continuous, _, starts = bank.source.timeline()
    lengths = np.diff(ptr)
    blocks = continuous[starts[:, None] + np.arange(8)]
    # The export plays seven complete blocks followed by half of the eighth.
    half = np.searchsorted(np.flatnonzero(x[:, 0] < 16), ptr)
    total = lengths[blocks[:, :7]].sum(1) + np.diff(half)[blocks[:, 7]]
    lead = np.count_nonzero(bank.pitch[:, :240], axis=1)
    return np.stack((lead, total - lead, total), 1)


class WindowSampler:
    """Sample with replacement. Equal label probability, equal windows within label."""

    def __init__(self, bank, seed):
        self.seed = seed
        count = np.bincount(bank.labels, minlength=len(LABELS))
        self.weights = 1.0 / (len(count) * count[bank.labels])
        self.cdf = self.weights.cumsum()
        self.cdf[-1] = 1.0

    def draw(self, step, size):
        rng = np.random.default_rng([self.seed, step])
        return np.searchsorted(self.cdf, rng.random(size), side="right")


def density(bank, counts, weights=None):
    result = {}
    for i, label in enumerate(LABELS):
        mask = bank.labels == i
        w = None if weights is None else weights[mask]
        result[label] = np.average(counts[mask], axis=0, weights=w).tolist()
    result["all"] = np.mean(list(result.values()), axis=0).tolist()
    return result


def references(tr, va, cfg):
    train = raw_counts(tr)
    family = FamilySampler(tr, tr.families, cfg["seed"])
    weights = np.diff(np.r_[0.0, family.cdf])
    new = WindowSampler(tr, cfg["seed"])
    result = dict(
        family=density(tr, train, weights),
        window=density(tr, train, new.weights),
        validation=density(va, raw_counts(va)),
    )
    for name, values in result.items():
        print(name, "lead, accompaniment, full", np.round(values["all"], 2), flush=True)
    return result
