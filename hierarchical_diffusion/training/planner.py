"""Step 6. Train the codebook planner."""

import torch
import torch.nn.functional as F

from hierarchical_diffusion.checkpoints import save
from hierarchical_diffusion.codebook import vocabulary_digest, vocabulary_text
from hierarchical_diffusion.models.planner import Planner
from hierarchical_diffusion.training.common import Log, load_data, parameter_count, update


def objective(logits, y, mask):
    losses = [
        F.cross_entropy(p[mask[:, :, j]], y[:, :, j][mask[:, :, j]]) for j, p in enumerate(logits)
    ]
    return torch.stack(losses)


def corrupt(y):
    b = len(y)
    t = torch.rand(b).clamp_min(0.08)
    t[t > 0.86] = 1.0
    mask = torch.rand(y.shape) < t[:, None, None]
    # One example in five keeps its chord progression visible.
    mask[torch.rand(b) < 0.2, :, 0] = False
    return y.masked_fill(mask, -1), mask, t


@torch.inference_mode()
def validate(net, val):
    """Average over neutral, density-conditioned and composer-conditioned predictions."""
    net.eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(450)
        y, density = val["tokens"], val["density"]
        x, mask, t = corrupt(y)
        zero = torch.zeros_like(density)
        conditions = [(density, zero), (zero, zero), (density, val["labels"])]
        losses = [objective(net(x, t, d, c), y, mask) for d, c in conditions]
        return torch.stack(losses).mean().item()


def train(run, steps=3000, batch=40):
    torch.manual_seed(275)
    data, val = load_data("plans")
    net = Planner()
    optimizer = torch.optim.AdamW(net.parameters(), betas=(0.9, 0.98))
    log = Log(run, "planner")
    best = float("inf")
    for step in range(steps + 1):
        if step:
            net.train()
            ix = torch.randint(len(data["tokens"]), (batch,))
            y = data["tokens"][ix]
            density = data["density"][ix].masked_fill(torch.rand(batch) < 0.20, 0)
            label = data["labels"][ix].masked_fill(torch.rand(batch) < 0.34, 0)
            x, mask, t = corrupt(y)
            loss = objective(net(x, t, density, label), y, mask).mean()
            optimizer.param_groups[0]["lr"] = 0.0013 * min(1.0, step / 80, (900 / step) ** 0.6)
            update(loss, optimizer, net.parameters())
        if step % 300 == 0 or step == steps:
            score = validate(net, val)
            log(step=step, parameters=parameter_count(net), validation=score)
            if score < best:
                best = score
                state = dict(model=net.state_dict(), step=step, vocabulary=vocabulary_digest())
                save(run / "planner.pt", state)
    (run / "vocabulary.json").write_text(vocabulary_text())
