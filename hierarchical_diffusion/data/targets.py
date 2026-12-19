"""Rhythm and harmony classes that supervise the residual network."""

import numpy as np
import torch

from hierarchical_diffusion import settings
from hierarchical_diffusion.models.polyphony import sounding
from hierarchical_diffusion.models.residual import CLUSTERS
from hierarchical_diffusion.settings import OFF

RADIX = np.array([1, 3, 9, 27, 81])


def rhythm_classes(duet):
    """Encode release, hold or attack in the four melody slots and bass slot of each beat."""
    slots = np.concatenate([duet[:, 0].reshape(-1, 64, 4), duet[:, 1, ::4, None]], axis=2)
    return np.where(slots < OFF, 2, slots - OFF) @ RADIX


def pitch_histograms(duet):
    """Count the sounding pitch classes in every half bar, normalized to one."""
    n = len(duet)
    active = sounding(duet)
    pc = np.where(active < OFF, (active + 21) % 12, 12)
    pc = pc.reshape(n, 2, 32, 8).transpose(0, 2, 1, 3).reshape(-1, 16)
    index = (pc + 13 * np.arange(n * 32)[:, None]).ravel()
    counts = np.bincount(index, minlength=n * 32 * 13).reshape(n * 32, 13)[:, :12].copy()
    counts = torch.from_numpy(counts).float()
    return counts / counts.sum(-1, keepdim=True).clamp_min(1)


def closest(x, centers):
    return (x @ centers.T - 0.5 * centers.square().sum(1)).argmax(1)


def fit_centers(histograms):
    """K-means on a random subset of the training histograms."""
    points = histograms[torch.randperm(len(histograms))[:120000]]
    centers = points[torch.randperm(len(points))[:CLUSTERS]].clone()
    for _ in range(30):
        index = closest(points, centers)
        counts = torch.bincount(index, minlength=CLUSTERS)
        total = torch.zeros_like(centers).index_add_(0, index, points)
        mean = total / counts[:, None].clamp_min(1)
        centers = torch.where(counts[:, None] > 0, mean, centers)
    return centers


def build():
    torch.manual_seed(391)
    out = settings.CACHE / "targets"
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        with np.load(settings.CACHE / "windows" / f"{split}.npz") as data:
            duet = data["duet"].astype("int64")
        histograms = pitch_histograms(duet)
        if split == "train":
            centers = fit_centers(histograms)
        harmony = closest(histograms, centers).view(-1, 32).numpy()
        np.savez(out / f"{split}.npz", rhythm=rhythm_classes(duet), harmony=harmony)
        print(split, len(duet), "windows with rhythm and harmony classes", flush=True)
