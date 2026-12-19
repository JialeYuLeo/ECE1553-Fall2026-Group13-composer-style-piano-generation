"""Step 4. Fit composer embeddings for the frozen structure and skeleton stages."""

import torch
import torch.nn.functional as F
from torch import nn

from hierarchical_diffusion.checkpoints import digest, load_stages, save
from hierarchical_diffusion.models.stages import STAGES
from hierarchical_diffusion.settings import LABELS
from hierarchical_diffusion.training.common import Log, inverse_frequency, load_data


def objective(stage, net, table, source, indices):
    data = {k: source[k][indices].long() for k in ("structure", "skeleton")}
    data["labels"] = torch.zeros(len(indices), dtype=torch.long)
    data["prompt"] = table(source["labels"][indices])
    y = data[stage]
    t = torch.rand(len(indices)).clamp(0.1, 1.0)
    t[t > 0.8] = 1
    mask = torch.rand(y.shape) < t[:, None, None]
    out = net(y.masked_fill(mask, -1), t, data)
    losses = [
        F.cross_entropy(logits[mask[:, :, j]], y[:, :, j][mask[:, :, j]])
        for j, logits in enumerate(out)
    ]
    return torch.stack(losses).mean()


@torch.inference_mode()
def validate(stage, net, table, source):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(305)
        pools = [torch.where(source["labels"] == i)[0] for i in range(1, 6)]
        losses = []
        for _ in range(12):
            ix = torch.cat([p[torch.randint(len(p), (5,))] for p in pools])
            losses.append(objective(stage, net, table, source, ix))
        return torch.stack(losses).mean().item()


def train(run, steps=800, batch=20):
    torch.manual_seed(901)
    stages, hashes = load_stages(run)
    data, val = load_data("windows")
    weights = inverse_frequency(data["labels"])
    tables = {}
    for stage in ("structure", "skeleton"):
        net = stages[stage]
        table = nn.Embedding(len(LABELS), STAGES[stage][2], padding_idx=0)
        nn.init.zeros_(table.weight)
        optimizer = torch.optim.AdamW(table.parameters(), lr=0.007)
        draws = torch.multinomial(weights, steps * batch, replacement=True).reshape(steps, batch)
        log = Log(run, f"composer_prompts/{stage}")
        best = float("inf")
        for step in range(steps + 1):
            if step:
                optimizer.zero_grad(set_to_none=True)
                objective(stage, net, table, data, draws[step - 1]).backward()
                optimizer.step()
            if step % 200 == 0 or step == steps:
                score = validate(stage, net, table, val)
                log(step=step, validation=score)
                if score < best:
                    best = score
                    tables[stage] = table.weight.detach().clone()
    parent = digest(run / "residual_neutral.pt")
    save(run / "composer_prompts.pt", dict(tables=tables, bases=hashes, parent=parent))
