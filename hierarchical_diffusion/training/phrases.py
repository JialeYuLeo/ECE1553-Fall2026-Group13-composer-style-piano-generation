"""Step 2. Fine-tune the four stages on windows with labelled phrase endings."""

import torch
import torch.nn.functional as F

from hierarchical_diffusion.checkpoints import read, save
from hierarchical_diffusion.models.stages import STAGES, PhraseDenoiser, anchors, targets
from hierarchical_diffusion.training.common import Log, inverse_frequency, load_data, update


def draw(data, count, batch):
    """Sample continuing, half and full endings equally often."""
    group = torch.tensor([0, 1, 2, 3, 2, 3])[data["labels"]]
    weights = inverse_frequency(group)
    return torch.multinomial(weights, count * batch, replacement=True).reshape(count, batch)


def examples(data, ix):
    return {k: v[ix].long() for k, v in data.items() if k != "ids"}


def objective(net, data, validation=False):
    y = targets(data, net.stage)
    b, n, _ = y.shape
    if validation:
        region, t = torch.ones(b, dtype=torch.long), torch.ones(b)
    else:
        # Mask random fields anywhere, or only in the last two, last four or all 16 bars.
        u = torch.rand(b)
        region = (u >= 0.4).long() + (u >= 0.7).long() + (u >= 0.9).long()
        t = torch.rand(b).clamp_min(0.07)
        t[(region == 3) | ((region != 0) & (torch.rand(b) < 0.6))] = 1.0
        data = dict(data, labels=data["labels"].masked_fill(torch.rand(b) < 0.20, 0))
    start = torch.tensor([0, 7 * n // 8, 3 * n // 4, 0])[region]
    inside = torch.arange(n)[None, :, None] >= start[:, None, None]
    mask = inside & (torch.rand(y.shape) < t[:, None, None])
    if net.stage == "melody":
        mask &= anchors(data["skeleton"]) < 0
    losses = []
    for j, logits in enumerate(net(y.masked_fill(mask, -1), t, data)):
        ce = F.cross_entropy(logits.transpose(1, 2), y[:, :, j], reduction="none")
        weight = mask[:, :, j].float()
        # Average per example, so fully masked clips do not outweigh short endings.
        losses.append(((ce * weight).sum(1) / weight.sum(1).clamp_min(1)).mean())
    return torch.stack(losses).mean()


@torch.inference_mode()
def validate(net, data, indices):
    net.eval()
    with torch.random.fork_rng(devices=[]):
        losses = [objective(net, examples(data, ix), validation=True) for ix in indices]
        return torch.stack(losses).mean().item()


def train_stage(stage, run, data, val, steps, batch=8):
    torch.manual_seed(177)
    net = PhraseDenoiser(stage)
    missing, extra = net.load_state_dict(read(run / "base" / f"{stage}.pt")["model"], strict=False)
    assert set(missing) == {"cue.weight", "landing.weight", "position_gate"} and not extra
    old = [p for name, p in net.named_parameters() if name not in missing]
    new = [p for name, p in net.named_parameters() if name in missing]
    optimizer = torch.optim.AdamW([{"params": old}, {"params": new}], betas=(0.9, 0.98))
    indices, val_indices = draw(data, steps, batch), draw(val, 16, 16)
    log = Log(run, stage)
    log(step=0, validation=validate(net, val, val_indices))
    best = float("inf")
    for step in range(1, steps + 1):
        net.train()
        scale = min(step / 50, 1.0, (650 / step) ** 0.5)
        for group, lr in zip(optimizer.param_groups, (1.3e-4, 0.0035)):
            group["lr"] = scale * lr
        loss = objective(net, examples(data, indices[step - 1]))
        update(loss, optimizer, net.parameters())
        if step % 200 == 0 or step == steps:
            score = validate(net, val, val_indices)
            log(step=step, validation=score)
            if score < best:
                best = score
                save(run / f"{stage}.pt", dict(model=net.state_dict(), step=step, val=score))


def train(run, steps=1200):
    data, val = load_data("phrases")
    for stage in STAGES:
        train_stage(stage, run, data, val, steps)
