"""Composer-conditioned decoder-only transformer over REMI tokens.

Conditioning (all from one learned composer embedding, index `n_styles` = null):
  1. Prefix token: the composer embedding occupies input slot 0 (v3 model B).
  2. Style adapters (Generality-to-Mastery, 2025): after every `adapter_every`-th block,
     h <- h + MLP([h ; s]). The last adapter layer is zero-initialised, so training starts
     from the plain prefix model and the adapters learn how much to re-inject.
  3. Classifier-free guidance: during training the composer is replaced by null with
     probability `cfg_drop_prob`, so the same model also learns the unconditional branch.

Batch conventions
  tokens   : (B, T) int64 REMI ids, padded with `pad_id`
  style_id : (B,) int64 composer label in [0, n_styles)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import Block, KVCache, RotaryEmbedding


PRESETS = {
    # Parameter counts include the default adapters (every 2nd layer).
    "tiny": dict(d_model=192, n_layers=4, n_heads=6),     # ~2M: fastest sanity checks
    "small": dict(d_model=256, n_layers=6, n_heads=8),    # ~5M: the v3 size
    "base": dict(d_model=384, n_layers=8, n_heads=6),     # ~16M: default
    "large": dict(d_model=512, n_layers=12, n_heads=8),   # ~44M: GnM scale (46M)
}


@dataclass
class TransformerConfig:
    vocab_size: int = 400
    pad_id: int = 0
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    mlp_ratio: int = 4
    context: int = 1024              # includes the composer prefix slot
    dropout: float = 0.1
    rope_base: float = 10_000.0
    n_styles: int = 5                # composer labels incl. OTHER (null is extra)
    cfg_drop_prob: float = 0.12
    adapter_every: int = 2           # 0 disables adapters (prefix-only, = v3 model B)
    adapter_hidden: int = 0          # 0 -> d_model
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class StyleAdapter(nn.Module):
    """Residual 2-layer MLP over [hidden ; composer embedding] (GnM style adapter)."""

    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(2 * d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """x (B, T, C), s (B, C)."""
        h = torch.cat([self.ln(x), s[:, None].expand(-1, x.size(1), -1)], dim=-1)
        return x + self.fc2(F.gelu(self.fc1(h)))


class ComposerTransformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        C = cfg.d_model
        self.tok_emb = nn.Embedding(cfg.vocab_size, C, padding_idx=cfg.pad_id)
        self.style_emb = nn.Embedding(cfg.n_styles + 1, C)          # last row = null
        self.drop = nn.Dropout(cfg.dropout)
        rope = RotaryEmbedding(C // cfg.n_heads, cfg.context, cfg.rope_base)
        self.blocks = nn.ModuleList(
            Block(C, cfg.n_heads, cfg.mlp_ratio, cfg.dropout, rope) for _ in range(cfg.n_layers)
        )
        k = cfg.adapter_every
        self.adapter_at = [i for i in range(cfg.n_layers) if k > 0 and (i + 1) % k == 0]
        self.adapters = nn.ModuleDict({
            str(i): StyleAdapter(C, cfg.adapter_hidden or C) for i in self.adapter_at
        })
        self.ln_f = nn.LayerNorm(C)
        self.head = nn.Linear(C, cfg.vocab_size, bias=False)
        self.apply(_init_weights)
        self.head.weight = self.tok_emb.weight                      # weight tying
        for a in self.adapters.values():                            # keep zero init
            nn.init.zeros_(a.fc2.weight)
            nn.init.zeros_(a.fc2.bias)

    @property
    def null_id(self) -> int:
        return self.cfg.n_styles

    def _style_ids(self, style_id: torch.Tensor, drop_style: bool) -> torch.Tensor:
        if drop_style:
            return torch.full_like(style_id, self.null_id)
        if self.training and self.cfg.cfg_drop_prob > 0:
            drop = torch.rand(style_id.shape, device=style_id.device) < self.cfg.cfg_drop_prob
            return torch.where(drop, torch.full_like(style_id, self.null_id), style_id)
        return style_id

    def forward(self, tokens, style_id, drop_style: bool = False,
                cache: KVCache | None = None):
        """Returns logits. Without a cache (or on the first cached call) the composer prefix
        is prepended, so logits has T + 1 positions and logits[:, t] predicts tokens[:, t]."""
        B, T = tokens.shape
        s = self.style_emb(self._style_ids(style_id, drop_style))    # (B, C)
        x = self.tok_emb(tokens)
        if cache is None or cache.length == 0:
            x = torch.cat([s[:, None], x], dim=1)
        if (cache.length if cache else 0) + x.size(1) > self.cfg.context:
            raise ValueError("context exceeded")
        x = self.drop(x)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cache=cache, layer=i)
            if i in self.adapter_at:
                x = self.adapters[str(i)](x, s)
        return self.head(self.ln_f(x))

    def loss(self, tokens, style_id, reduction: str = "mean"):
        """Next-token cross-entropy over (B, T) tokens; padding ignored.
        Slot 0 (the composer prefix) predicts the first token."""
        logits = self(tokens[:, :-1], style_id)                       # (B, T, V)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                               tokens.reshape(-1), ignore_index=self.cfg.pad_id,
                               reduction=reduction)


def _init_weights(m: nn.Module):
    if isinstance(m, (nn.Linear, nn.Embedding)):
        nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_checkpoint(path, map_location="cpu"):
    """Returns (model, checkpoint dict). The checkpoint stores the config as a plain dict,
    the composer label map and the tokenizer path, so no pickled classes are needed."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = ComposerTransformer(TransformerConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model, ckpt
