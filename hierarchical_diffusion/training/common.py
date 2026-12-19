"""Helpers shared by the training steps."""

import json
import time

import numpy as np
import torch

from hierarchical_diffusion import settings


def load_split(folder, split):
    with np.load(settings.CACHE / folder / f"{split}.npz") as data:
        return {name: torch.from_numpy(data[name]) for name in data.files}


def load_data(folder):
    """Return the training and validation sets and check that they share no performance."""
    train, val = (load_split(folder, split) for split in ("train", "validation"))
    assert set(train["ids"].tolist()).isdisjoint(val["ids"].tolist())
    return train, val


def parameter_count(net):
    return sum(p.numel() for p in net.parameters())


def inverse_frequency(groups):
    """Sampling weights that give every group the same total probability."""
    return 1 / torch.bincount(groups)[groups]


def update(loss, optimizer, parameters):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()


class Log:
    """Print metrics and append them to metrics.jsonl in the run folder."""

    def __init__(self, run, step_name):
        self.path = run / "metrics.jsonl"
        self.name = step_name
        self.start = time.monotonic()

    def __call__(self, **values):
        seconds = round(time.monotonic() - self.start, 1)
        line = json.dumps(dict(network=self.name, **values, seconds=seconds))
        print(line, flush=True)
        with self.path.open("a") as file:
            print(line, file=file)
