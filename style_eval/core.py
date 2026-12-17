"""Reference set of real clips per composer, and the four style scores.

For a clip embedding e and composer c:
  probe     P(c | e) from a logistic-regression probe trained on real clips (class-balanced)
  knn       share of the k nearest real clips (cosine) that belong to c
  centroid  cosine similarity between e and the mean real embedding of c
For a set of generated clips for composer c:
  frechet   Fréchet distance to the real clips of c (lower = closer), reported next to
            the real-vs-real distance at the same sample size so its scale can be read.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def l2n(x):
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8, None)


class Reference:
    def __init__(self, emb: np.ndarray, labels: np.ndarray, pieces: np.ndarray, label_names):
        keep = np.isin(labels, label_names)
        self.emb, self.labels, self.pieces = emb[keep], labels[keep], pieces[keep]
        self.names = list(label_names)
        self.scaler = StandardScaler().fit(self.emb)
        self.probe = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)
        self.probe.fit(self.scaler.transform(self.emb), self.labels)
        self.unit = l2n(self.emb)
        self.centroids = {c: l2n(self.emb[self.labels == c].mean(0)) for c in self.names}

    def probe_proba(self, e):
        p = self.probe.predict_proba(self.scaler.transform(np.atleast_2d(e)))
        order = [list(self.probe.classes_).index(c) for c in self.names]
        return p[:, order]

    def knn_share(self, e, k=10, only=None):
        """Share of the k nearest real clips per label. `only`: restrict the neighbours to
        clips of these labels (e.g. the named composers, so "other" can't absorb a sample)."""
        unit, labels = self.unit, self.labels
        if only is not None:
            m = np.isin(labels, list(only))
            unit, labels = unit[m], labels[m]
        sims = l2n(np.atleast_2d(e)) @ unit.T
        idx = np.argsort(-sims, axis=1)[:, :k]
        lab = labels[idx]
        return np.stack([(lab == c).mean(1) for c in self.names], axis=1)

    def centroid_cos(self, e):
        u = l2n(np.atleast_2d(e))
        return np.stack([u @ self.centroids[c] for c in self.names], axis=1)


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    """Fréchet distance between Gaussians fitted to two embedding sets (as in FID/FMD).
    Strongly biased by sample size: only compare values computed with the same n."""
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        covmean = linalg.sqrtm(s1 @ s2)
    if isinstance(covmean, tuple):          # older SciPy returns (sqrtm, error)
        covmean = covmean[0]
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def piece_vote(proba, pieces):
    """Average clip probabilities per piece -> one prediction per piece."""
    out = {}
    for p in np.unique(pieces):
        out[p] = proba[pieces == p].mean(0)
    return out
