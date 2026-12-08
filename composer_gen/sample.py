"""Generation: continue a clip with temperature + top-p, and a CFG style-strength dial.

guidance = 1.0 -> plain conditional sampling
guidance > 1.0 -> push harder toward the requested style
guidance = 0.0 -> unconditional
For model D the "no style" branch is the same prompt with the reference replaced by MASK
tokens (`uncond_prompt`, v3); D models trained without reference dropout ignore guidance.

v3 clip-free guidance (`clip_guidance` = a, 0 = off): a third branch sees the requested
style but NOT the starting clip (`free_prompt`; empty for B/C, reference + BOS for D) and
the logits move toward it:  l = l_c + (g - 1)(l_c - l_u) + a (l_free - l_c).
a = 1 replaces the clip-conditioned prediction with the clip-free one; 0 < a < 1 loosens
the clip's grip, which is what wins when a request conflicts with the clip.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .layers import KVCache
from .models import StyleLSTM, StyleTransformer


def top_p_sample(logits: torch.Tensor, temperature: float, top_p: float,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """logits (B, V) -> (B,) sampled ids."""
    if temperature <= 0:
        return logits.argmax(-1)
    probs = F.softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        sorted_p, idx = probs.sort(dim=-1, descending=True)
        # keep the smallest set whose mass reaches top_p (always keep the top token)
        drop = sorted_p.cumsum(-1) - sorted_p > top_p
        sorted_p = sorted_p.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, idx, sorted_p)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


class _Branch:
    """One forward stream (conditional or unconditional) with its own cache/state."""

    def __init__(self, model, style_id, style_vec, drop_style):
        self.model, self.style_id, self.style_vec = model, style_id, style_vec
        self.drop_style = drop_style
        self.is_lstm = isinstance(model, StyleLSTM)
        self.cache = None if self.is_lstm else KVCache(len(model.blocks))
        self.state = None

    def step(self, tokens: torch.Tensor) -> torch.Tensor:
        """Feed tokens, return logits for the next token (B, V)."""
        if self.is_lstm:
            logits, self.state = self.model(tokens, self.style_id, self.drop_style, self.state)
        else:
            logits = self.model(tokens, self.style_id, self.style_vec, self.drop_style,
                                cache=self.cache)
        return logits[:, -1]


@torch.no_grad()
def generate(model, prompt: torch.Tensor, n_new: int = 500, *, style_id=None,
             style_vec=None, temperature: float = 1.0, top_p: float = 0.95,
             guidance: float = 1.0, eos_id: int | None = None,
             banned_ids: list[int] | None = None,
             generator: torch.Generator | None = None,
             uncond_prompt: torch.Tensor | None = None,
             clip_guidance: float = 0.0,
             free_prompt: torch.Tensor | None = None) -> torch.Tensor:
    """prompt: (B, T) starting clip (for D, the composer's bars go here).
    Returns (B, n_new) newly generated tokens only (what the judge should score)."""
    model.eval()
    if isinstance(model, StyleTransformer):
        prefix = 1 if model.has_prefix else 0
        need = prefix + prompt.size(1) + n_new - 1
        if need > model.cfg.context:
            raise ValueError(f"prompt ({prompt.size(1)}) + n_new ({n_new}) exceeds context "
                             f"{model.cfg.context}; shorten the prompt")
    uses_style = not (isinstance(model, StyleTransformer) and model.cfg.style_mode == "prompt")
    use_cfg = guidance != 1.0 and (uses_style or uncond_prompt is not None)
    use_free = clip_guidance != 0.0
    if use_free and free_prompt is None:
        free_prompt = prompt[:, :0]

    cond = _Branch(model, style_id, style_vec, drop_style=False)
    uncond = _Branch(model, style_id, style_vec, drop_style=uses_style) if use_cfg else None
    free = _Branch(model, style_id, style_vec, drop_style=False) if use_free else None

    out = []
    feed = prompt
    first = True
    for _ in range(n_new):
        lc = cond.step(feed)
        logits = lc
        if use_cfg:
            u = uncond.step(uncond_prompt if (first and uncond_prompt is not None) else feed)
            logits = u + guidance * (lc - u)
        if use_free:
            f = free.step(free_prompt if first else feed)
            logits = logits + clip_guidance * (f - lc)
        first = False
        logits = logits.float()
        if banned_ids:
            logits[:, banned_ids] = float("-inf")
        nxt = top_p_sample(logits, temperature, top_p, generator)
        out.append(nxt)
        if eos_id is not None and bool((nxt == eos_id).all()):
            break
        feed = nxt[:, None]
    return torch.stack(out, dim=1)
