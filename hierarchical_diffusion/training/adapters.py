"""Step 7. Train composer adapters for melody and bass with a contrastive loss."""

import torch
import torch.nn.functional as F

from hierarchical_diffusion.checkpoints import digest, load_backbone, save
from hierarchical_diffusion.models.adapters import ADAPTED, ComposerAdapter
from hierarchical_diffusion.models.residual import context
from hierarchical_diffusion.settings import OFF
from hierarchical_diffusion.training.common import Log, update
from hierarchical_diffusion.training.residual import corrupt, load_windows

CLASSES = torch.arange(1, 5)  # the four target composers


def draw(data, steps, per_class):
    pools = [torch.where(data["labels"] == c)[0] for c in CLASSES]
    return torch.cat([p[torch.randint(len(p), (steps, per_class))] for p in pools], 1)


def score(stages, residual, batch, labels):
    """Score the same masked input under K labels. Returns [batch, K, beat, slot, symbol]."""
    stage, data, _, _, x, t = batch
    b, k = labels.shape
    ctx = {key: value.repeat_interleave(k, 0) for key, value in data.items()}
    ctx["composer"] = labels.flatten()
    x, t = x.repeat_interleave(k, 0), t.repeat_interleave(k, 0)
    bass = stage == "bass"
    with torch.no_grad():
        correction, _, _ = residual(context(x, ctx, bass), t, ctx, bass)
    logits = torch.stack(stages[stage](x, t, ctx), 2) + correction
    return logits.view(b, k, *logits.shape[1:])


def pitch_loss(clean, mask, logits):
    """Sum the negative log likelihood of hidden pitches, ignoring holds and releases."""
    row, beat, slot = torch.where(mask & (clean < OFF))
    pitch = clean[row, beat, slot]
    log_p = logits[row, :, beat, slot, :OFF].log_softmax(-1)
    nll = -log_p.gather(2, pitch[:, None, None].expand(-1, logits.size(1), 1)).squeeze(-1)
    total = nll.new_zeros(logits.shape[:2]).index_add(0, row, nll)
    return total, row.bincount(minlength=len(clean))


@torch.inference_mode()
def validate(stages, residual, val):
    """Return the mean pitch loss of melody and bass, weighting composers equally."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5317)
        indices = draw(val, 12, 4)
        result = []
        for bass in (False, True):
            values = []
            for ix in indices:
                batch = corrupt(val, ix, bass, style=True, validation=True)
                logits = score(stages, residual, batch, val["labels"][ix, None])
                total, count = pitch_loss(batch[2], batch[3], logits)
                values.append(torch.stack([total[:, 0], count]))
            total, count = torch.cat(values, 1).view(2, -1, 4, 4).sum((1, 3))
            result.append((total / count).mean().item())
        return result


def train(run, steps=1200, weight=0.15):
    torch.manual_seed(471)
    data, val = load_windows()
    stages, residual, _ = load_backbone(run)
    for stage in ADAPTED:
        stages[stage] = ComposerAdapter(stages[stage])
    tables = [stages[stage].style.weight for stage in ADAPTED]
    optimizer = torch.optim.AdamW(tables, lr=0.002, weight_decay=0.05)
    indices = draw(data, steps, 3)
    log = Log(run, "composer_adapters")
    best = validate(stages, residual, val)
    log(step=0, validation=best)
    parents = {name: digest(run / name) for name in ("residual.pt", "composer_prompts.pt")}
    state = dict(parents=parents, weight=weight, steps=[0, 0])
    state.update({stage: {"weight": p.detach().clone()} for stage, p in zip(ADAPTED, tables)})
    for step, ix in enumerate(indices, 1):
        batch = corrupt(data, ix, bass=step % 2 == 0, style=True, validation=True)
        _, ctx, clean, mask, _, _ = batch
        labels = ctx["composer"]
        wrong = (labels - 1 + torch.randint(1, 4, (len(ix),))) % 4 + 1
        logits = score(stages, residual, batch, torch.stack([labels, wrong], 1))
        total, count = pitch_loss(clean, mask, logits)
        loss = F.cross_entropy(logits[:, 0][mask], clean[mask])
        loss = loss + total[:, 0].sum() / count.sum().clamp_min(1)
        # The correct composer should explain the hidden pitches better than a wrong one.
        gap = (total[:, 0] - total[:, 1]) / count.clamp_min(1).sqrt()
        loss = loss + weight * F.softplus(gap).mean()
        update(loss, optimizer, tables)
        if step % 200 == 0 or step == steps:
            result = validate(stages, residual, val)
            log(step=step, validation=result)
            # Melody and bass keep their own best step.
            for j, stage in enumerate(ADAPTED):
                if result[j] < best[j]:
                    best[j] = result[j]
                    state["steps"][j] = step
                    state[stage] = {"weight": tables[j].detach().clone()}
            save(run / "composer_adapters.pt", state)
