"""Steps 3 and 5. Fit the residual network to the frozen cascade, then add composer labels."""

import math

import torch
import torch.nn.functional as F

from hierarchical_diffusion.checkpoints import digest, load_residual, load_stages, save
from hierarchical_diffusion.models.residual import Residual, context
from hierarchical_diffusion.models.stages import anchors, targets
from hierarchical_diffusion.training.common import (
    Log,
    inverse_frequency,
    load_data,
    load_split,
    parameter_count,
    update,
)

# These start at zero or act as small readout tables, so they use a higher learning rate.
FAST = ("interval", "rhythm_readout.weight", "color_readout.weight", "style.weight")


def load_windows():
    """Add rhythm and harmony classes to the 16-bar windows."""
    data, val = load_data("windows")
    for split, part in (("train", data), ("validation", val)):
        part.update(load_split("targets", split))
    return data, val


def corrupt(source, indices, bass, style=False, validation=False):
    """Mask the melody or bass of a batch. Earlier stages stay visible."""
    data = {k: source[k][indices].long() for k in ("duet", "structure", "skeleton")}
    n = len(indices)
    data["labels"] = torch.zeros(n, dtype=torch.long)
    data["composer"] = (source["labels"][indices] if style else data["labels"]).clone()
    if not validation:
        data["composer"][torch.rand(n) < 0.15] = 0
    stage = "bass" if bass else "melody"
    clean = targets(data, stage)
    t = torch.rand(n).clamp_min(0.06)
    t[t > 0.85] = 1.0
    mask = torch.rand(clean.shape) < t[:, None, None]
    if not bass:
        mask &= anchors(data["skeleton"]) < 0
    return stage, data, clean, mask, clean.masked_fill(mask, -1), t


def objective(net, stages, source, indices, bass, style, validation=False):
    stage, data, clean, mask, noisy, t = corrupt(source, indices, bass, style, validation)
    with torch.no_grad():
        base = torch.stack(stages[stage](noisy, t, data), dim=2)
    correction, rhythm, harmony = net(context(noisy, data, bass), t, data, bass)
    loss = F.cross_entropy((base + correction)[mask], clean[mask])
    if validation:
        return loss
    rhythm_loss = F.cross_entropy(
        rhythm.flatten(0, 1), source["rhythm"][indices].long().reshape(-1)
    )
    harmony_loss = F.cross_entropy(
        harmony.flatten(0, 1), source["harmony"][indices].long().reshape(-1)
    )
    return loss + 0.10 * rhythm_loss + 0.10 * harmony_loss


@torch.inference_mode()
def validate(net, stages, val, style):
    net.eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(812)
        pools = [torch.where(val["labels"] == j)[0] for j in range(1, 6)]
        scores = []
        for _ in range(8):
            ix = torch.cat([p[torch.randint(len(p), (3,))] for p in pools])
            pair = [objective(net, stages, val, ix, bass, style, True) for bass in (False, True)]
            scores.append(torch.stack(pair))
    return torch.stack(scores).mean(0)


def fit(net, cascade, run, name, style, steps, batch, parent=""):
    data, val = load_windows()
    stages, hashes = cascade
    if style:
        weights = inverse_frequency(data["labels"])
        draws = torch.multinomial(weights, steps * batch, replacement=True).reshape(steps, batch)
    else:
        draws = torch.randint(len(data["ids"]), (steps, batch))
    slow = [p for key, p in net.named_parameters() if key not in FAST]
    fast = [p for key, p in net.named_parameters() if key in FAST]
    optimizer = torch.optim.AdamW([{"params": slow}, {"params": fast}], betas=(0.9, 0.98))
    rates = (0.00026, 0.009) if style else (0.0011, 0.024)
    log = Log(run, name)
    best = math.inf
    for step in range(steps + 1):
        if step:
            net.train()
            scale = min(1.0, step / 55, (900 / step) ** 0.5)
            for group, lr in zip(optimizer.param_groups, rates):
                group["lr"] = lr * scale
            # Alternate between melody and bass.
            loss = objective(net, stages, data, draws[step - 1], bool(step % 2), style)
            update(loss, optimizer, net.parameters())
        if step % 300 == 0 or step == steps:
            score = validate(net, stages, val, style)
            log(step=step, parameters=parameter_count(net), validation=score.tolist())
            if score.mean().item() < best:
                best = score.mean().item()
                state = dict(model=net.state_dict(), step=step, bases=hashes, parent=parent)
                save(run / f"{name}.pt", state)


def train_neutral(run, steps=3300, batch=12):
    torch.manual_seed(509)
    cascade = load_stages(run)
    fit(Residual(), cascade, run, "residual_neutral", False, steps, batch)


def train_composer(run, steps=1800, batch=12):
    torch.manual_seed(510)
    cascade = load_stages(run)
    neutral = run / "residual_neutral.pt"
    net, _ = load_residual(neutral, style=False)
    net.enable_style()
    fit(net, cascade, run, "residual", True, steps, batch, parent=digest(neutral))
