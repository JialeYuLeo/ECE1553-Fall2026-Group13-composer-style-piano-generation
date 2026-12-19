"""Step 8. Train the second bass pass that adds notes around the sounding bass."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from hierarchical_diffusion import settings
from hierarchical_diffusion.checkpoints import digest, save
from hierarchical_diffusion.models.polyphony import PolyphonicBass
from hierarchical_diffusion.training.common import (
    Log,
    inverse_frequency,
    load_data,
    parameter_count,
    update,
)


def objective(net, data, indices, validation=False):
    x, y, label = (data[name][indices].long() for name in ("x", "y", "labels"))
    t = torch.rand(len(indices)).clamp_min(0.08)
    t[t > 0.85] = 1.0
    if not validation:
        label = label.masked_fill(torch.rand(len(label)) < 0.12, 0)
    mask = torch.rand(y.shape) < t[:, None]
    logits = net(y.masked_fill(mask, -1), t, x, label)
    return F.cross_entropy(logits[mask], y[mask])


@torch.no_grad()
def validate(net, val):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(371)
        batches = torch.randperm(len(val["x"]))[:384].split(16)
        return torch.stack([objective(net, val, ix, True) for ix in batches]).mean().item()


def train(run, steps=4000, batch=16, lr=0.0016):
    torch.manual_seed(8341)
    data, val = load_data("voicings")
    net = PolyphonicBass(np.load(settings.CACHE / "voicings/vocab.npy"))
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    weights = inverse_frequency(data["labels"])
    indices = torch.multinomial(weights, steps * batch, replacement=True).view(steps, batch)
    parent = digest(run / "composer_adapters.pt")
    log = Log(run, "polyphonic_bass")
    best = validate(net, val)
    log(step=0, parameters=parameter_count(net), validation=best)
    for step, ix in enumerate(indices, 1):
        decay = 0.55 + 0.45 * math.cos(step * math.pi / steps)
        optimizer.param_groups[0]["lr"] = lr * min(1.0, step / 80) * decay
        update(objective(net, data, ix), optimizer, net.parameters())
        if step % 250 == 0 or step == steps:
            score = validate(net, val)
            log(step=step, validation=score)
            if score < best:
                best = score
                state = dict(model=net.state_dict(), step=step, validation=score, parent=parent)
                save(run / "polyphonic_bass.pt", state)
