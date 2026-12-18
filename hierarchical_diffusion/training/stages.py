"""Step 1. Train structure, skeleton, melody and bass denoisers from scratch."""

import torch
import torch.nn.functional as F

from hierarchical_diffusion.checkpoints import save
from hierarchical_diffusion.models.stages import STAGES, StageDenoiser, anchors, targets
from hierarchical_diffusion.settings import HOLD
from hierarchical_diffusion.training.common import Log, load_data, parameter_count, update


def objective(net, batch, validation=False):
    """Masked cross-entropy per field, at a random masking rate per example."""
    y = targets(batch, net.stage)
    b, n, _ = y.shape
    if validation:
        t = torch.full((b,), 0.65)
    else:
        t = torch.rand(b).clamp_min(0.04)
        t[t > 0.86] = 1.0
    mask = torch.rand(y.shape) < t[:, None, None]
    if not validation:
        # A quarter of the examples hide one contiguous span instead of random fields.
        region = (net.idx[None, :] / n - torch.rand(b, 1)) % 1
        span = (region < t[:, None])[:, :, None]
        mask = torch.where(torch.rand(b, 1, 1) < 0.25, span, mask)
    if net.stage == "melody":
        mask = mask & (anchors(batch["skeleton"]) < 0)
    losses = []
    for j, logits in enumerate(net(y.masked_fill(mask, -1), t, batch)):
        labels = y[:, :, j]
        weights = mask[:, :, j].float()
        if not validation and net.stage in ("melody", "bass"):
            # Holds are very common, so they count less.
            weights = weights * torch.where(labels == HOLD, 0.58, 1.0)
        ce = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        losses.append((weights * ce).sum() / weights.sum().clamp_min(1))
    return torch.stack(losses)


def draw(data, batch):
    ix = torch.randint(len(data["duet"]), (batch,))
    return {k: data[k][ix].long() for k in ("duet", "structure", "skeleton")}


@torch.no_grad()
def validate(net, val):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        net.eval()
        losses = [objective(net, draw(val, 16), validation=True) for _ in range(8)]
        net.train()
    return torch.stack(losses).mean(0).mean().item()


def train_stage(stage, run, data, val, steps, batch=8, lr=0.0006):
    torch.manual_seed(42)
    net = StageDenoiser(stage)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, betas=(0.9, 0.98))
    log = Log(run, f"base/{stage}")
    log(step=0, parameters=parameter_count(net), validation=validate(net, val))
    best = float("inf")
    for step in range(1, steps + 1):
        optimizer.param_groups[0]["lr"] = lr * min(step / 100, 1.0, (1500 / step) ** 0.5)
        loss = objective(net, draw(data, batch)).mean()
        update(loss, optimizer, net.parameters())
        if step % 250 == 0 or step == steps:
            score = validate(net, val)
            log(step=step, validation=score)
            if score < best:
                best = score
                save(run / "base" / f"{stage}.pt", dict(model=net.state_dict(), step=step))


def train(run, steps=6000):
    (run / "base").mkdir(exist_ok=True)
    data, val = load_data("windows")
    for stage in STAGES:
        train_stage(stage, run, data, val, steps)
