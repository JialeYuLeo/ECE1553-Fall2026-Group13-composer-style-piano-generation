"""Compare candidate labels with the exact same teacher-forced melody."""

import torch
import torch.nn.functional as F

from vae.settings import LABELS


def candidates(model, tokens):
    """No gold composer argument. Columns always follow the five label IDs."""
    n, t = tokens.shape
    k = len(LABELS)
    size = model.base.size
    labels = torch.arange(k, device=tokens.device).repeat(n)
    raw, _ = model(tokens.repeat_interleave(k, dim=0), None, labels)
    raw = raw.view(n, k, t, size)
    active = (tokens > 0) & (tokens < size)
    i, j = active.nonzero(as_tuple=True)
    # The code for rest is zero. Marginalize all token variants of each pitch.
    logits = raw[i, :, j, 1:].float()
    match = model.pitch[tokens[i, j]][:, None] == model.pitch[1:size]
    logp = torch.logsumexp(logits.masked_fill(~match[:, None, :], -torch.inf), -1)
    logp = logp - torch.logsumexp(logits, -1)
    count = active.sum(1)
    scores = logp.new_zeros(n, k).index_add(0, i, logp) / count.clamp_min(1).sqrt()[:, None]
    return raw, scores, count > 0


def losses(model, tokens, labels):
    raw, scores, valid = candidates(model, tokens)
    known = tokens.masked_fill(tokens == model.base.size, -100)
    correct = raw[torch.arange(len(tokens), device=tokens.device), labels]
    ce = F.cross_entropy(correct.flatten(0, 1).float(), known.flatten(), reduction="sum")
    style = F.cross_entropy(scores, labels.masked_fill(~valid, -100), reduction="sum")
    return ce, style


@torch.inference_mode()
def monitor(model, va, cfg):
    ids = va.fixed(cfg)
    parts = []
    for j in range(0, len(ids), cfg["batch"]):
        tok, _, y = va.batch(ids[j : j + cfg["batch"]])
        raw, scores, valid = candidates(model, tok)
        del raw
        ce = F.cross_entropy(scores, y.masked_fill(~valid, -100), reduction="sum")
        parts.append(torch.stack([ce, ((scores.argmax(1) == y) & valid).sum(), valid.sum()]))
    ce, hits, n = torch.stack(parts).sum(0).tolist()
    if not n:
        raise ValueError("No valid validation attacks")
    print(
        f"Pitch-only score on fixed windows  CE {ce / n:.4f}  accuracy {hits / n:.2%}  n={int(n)}"
    )
    return dict(pitch_ce=ce / n, pitch_accuracy=hits / n, pitch_windows=int(n))
