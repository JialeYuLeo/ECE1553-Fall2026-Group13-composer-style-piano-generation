"""Models A (LSTM), B/C/D (style-conditioned transformer) and J (judge).

Batch conventions
-----------------
tokens    : (B, T) int64 MidiTok REMI ids, padded with `pad_id`.
style_id  : (B,)  int64 composer index in [0, n_styles)   -- label mode (A, B)
style_vec : (B, style_dim) float judge embedding          -- encoder mode (C)
prompt mode (D) takes neither: the chunk itself starts with the composer's bars.

Style "null" (for classifier-free guidance) is index `n_styles` in label mode and a
learned null vector in encoder mode. During training the style is replaced by null
with probability `cfg_drop_prob`; pass `drop_style=True` at generation for the
unconditional branch.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import JudgeConfig, LSTMConfig, TransformerConfig
from .layers import Block, KVCache, RotaryEmbedding


def _cfg_mask(batch: int, p: float, training: bool, device) -> torch.Tensor:
    """True where the style should be replaced by the null style."""
    if not training or p <= 0:
        return torch.zeros(batch, dtype=torch.bool, device=device)
    return torch.rand(batch, device=device) < p


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- B, C, D
class StyleTransformer(nn.Module):
    """Decoder-only transformer. `cfg.style_mode` selects model B, C or D.

    label   (B): a learned composer embedding occupies prefix slot 0.
    encoder (C): the judge's style vector is projected to d_model, used as prefix
                 slot 0 and also added to every token embedding (as SV2TTS does
                 with the speaker embedding).
    prompt  (D): no prefix; plain language model over the chunk.
    """

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        if cfg.style_mode == "label":
            self.style_emb = nn.Embedding(cfg.n_styles + 1, cfg.d_model)   # +1 = null
        elif cfg.style_mode == "encoder":
            self.style_proj = nn.Linear(cfg.style_dim, cfg.d_model)
            self.null_style = nn.Parameter(torch.zeros(cfg.style_dim))
        self.drop = nn.Dropout(cfg.dropout)
        rope = RotaryEmbedding(cfg.d_model // cfg.n_heads, cfg.context, cfg.rope_base)
        self.blocks = nn.ModuleList(
            Block(cfg.d_model, cfg.n_heads, cfg.mlp_ratio, cfg.dropout, rope)
            for _ in range(cfg.n_layers)
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight                             # weight tying
        self.apply(_init_weights)

    @property
    def has_prefix(self) -> bool:
        return self.cfg.style_mode in ("label", "encoder")

    def _style(self, B, device, style_id, style_vec, drop_style):
        """Returns (prefix (B,1,C) | None, additive (B,1,C) | None)."""
        mode = self.cfg.style_mode
        if mode == "prompt":
            return None, None
        drop = _cfg_mask(B, self.cfg.cfg_drop_prob, self.training, device)
        if drop_style:
            drop = torch.ones_like(drop)
        if mode == "label":
            sid = torch.where(drop, torch.full_like(style_id, self.cfg.n_styles), style_id)
            return self.style_emb(sid)[:, None], None
        vec = torch.where(drop[:, None], self.null_style.expand(B, -1), style_vec)
        s = self.style_proj(vec)[:, None]
        return s, s

    def forward(self, tokens, style_id=None, style_vec=None, drop_style=False,
                cache: KVCache | None = None):
        """Returns logits (B, T', V). With a prefix and no cache, T' = T + 1 and
        logits[:, t] predicts tokens[:, t] (slot 0 predicts the first token).
        Without a prefix, logits[:, t] predicts tokens[:, t + 1]."""
        B, T = tokens.shape
        x = self.tok_emb(tokens)
        prefix, add = None, None
        first_call = cache is None or cache.length == 0
        if self.has_prefix:
            prefix, add = self._style(B, tokens.device, style_id, style_vec, drop_style)
            if add is not None:
                x = x + add
            if first_call:
                x = torch.cat([prefix, x], dim=1)
        assert (cache.length if cache else 0) + x.size(1) <= self.cfg.context, "context exceeded"
        x = self.drop(x)
        for i, blk in enumerate(self.blocks):
            x = blk(x, causal=True, cache=cache, layer=i)
        return self.head(self.ln_f(x))

    def loss(self, tokens, style_id=None, style_vec=None, loss_mask=None, reduction="mean"):
        """Next-token cross-entropy, ignoring padding.
        loss_mask (B, T) bool: which tokens count as targets (D masks its reference bars)."""
        target = tokens.clone()
        if loss_mask is not None:
            target[~loss_mask] = self.cfg.pad_id
        if self.has_prefix:
            logits = self(tokens[:, :-1], style_id, style_vec)   # T outputs incl. slot 0
        else:
            logits = self(tokens[:, :-1])
            target = target[:, 1:]
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), target.reshape(-1),
                               ignore_index=self.cfg.pad_id, reduction=reduction)


# --------------------------------------------------------------------------- A
class StyleLSTM(nn.Module):
    """Baseline A. The composer embedding is fed as the first input step."""

    def __init__(self, cfg: LSTMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_embed, padding_idx=cfg.pad_id)
        self.style_emb = nn.Embedding(cfg.n_styles + 1, cfg.d_embed)
        self.lstm = nn.LSTM(cfg.d_embed, cfg.d_hidden, cfg.n_layers, batch_first=True,
                            dropout=cfg.dropout if cfg.n_layers > 1 else 0.0)
        self.drop = nn.Dropout(cfg.dropout)
        self.proj = nn.Linear(cfg.d_hidden, cfg.d_embed)
        self.head = nn.Linear(cfg.d_embed, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

    def forward(self, tokens, style_id=None, drop_style=False, state=None):
        """state=None: prepend style step (T+1 outputs). Otherwise continue from state."""
        B = tokens.size(0)
        x = self.tok_emb(tokens)
        if state is None:
            drop = _cfg_mask(B, self.cfg.cfg_drop_prob, self.training, tokens.device)
            if drop_style:
                drop = torch.ones_like(drop)
            sid = torch.where(drop, torch.full_like(style_id, self.cfg.n_styles), style_id)
            x = torch.cat([self.style_emb(sid)[:, None], x], dim=1)
        h, state = self.lstm(self.drop(x), state)
        return self.head(self.proj(self.drop(h))), state

    def loss(self, tokens, style_id=None, style_vec=None, loss_mask=None, reduction="mean"):
        target = tokens.clone()
        if loss_mask is not None:
            target[~loss_mask] = self.cfg.pad_id
        logits, _ = self(tokens[:, :-1], style_id)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), target.reshape(-1),
                               ignore_index=self.cfg.pad_id, reduction=reduction)


# --------------------------------------------------------------------------- J
class Judge(nn.Module):
    """Bidirectional encoder. `embed()` gives the unit-norm style summary used by
    model C; `forward()` gives composer logits used for scoring."""

    def __init__(self, cfg: JudgeConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        rope = RotaryEmbedding(cfg.d_model // cfg.n_heads, cfg.context, cfg.rope_base)
        self.blocks = nn.ModuleList(
            Block(cfg.d_model, cfg.n_heads, cfg.mlp_ratio, cfg.dropout, rope)
            for _ in range(cfg.n_layers)
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.to_style = nn.Linear(cfg.d_model, cfg.style_dim)
        self.classifier = nn.Linear(cfg.style_dim, cfg.n_classes)
        self.drop = nn.Dropout(cfg.dropout)
        self.apply(_init_weights)

    def embed(self, tokens) -> torch.Tensor:
        """(B, T<=512) -> (B, style_dim), L2-normalised. Masked mean-pool over tokens."""
        pad = tokens == self.cfg.pad_id
        x = self.drop(self.tok_emb(tokens))
        for blk in self.blocks:
            x = blk(x, causal=False, key_padding_mask=pad)
        x = self.ln_f(x)
        keep = (~pad).unsqueeze(-1).float()
        pooled = (x * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        return F.normalize(self.to_style(pooled).float(), dim=-1)

    def forward(self, tokens) -> torch.Tensor:
        return self.classifier(self.embed(tokens))

    def loss(self, tokens, labels):
        return F.cross_entropy(self(tokens), labels)

    @torch.no_grad()
    def centroid(self, clips: torch.Tensor) -> torch.Tensor:
        """Style summary from a few example clips (N, T) -> (style_dim,), as in GE2E."""
        return F.normalize(self.embed(clips).mean(0), dim=-1)


# --------------------------------------------------------------------------- helpers
def _init_weights(m: nn.Module):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, std=0.02)


def build_model(name: str, vocab_size: int, **overrides) -> nn.Module:
    """name in {'A', 'B', 'C', 'D', 'J'}."""
    name = name.upper()
    if name == "A":
        return StyleLSTM(LSTMConfig(vocab_size=vocab_size, **overrides))
    if name in "BCD":
        mode = {"B": "label", "C": "encoder", "D": "prompt"}[name]
        return StyleTransformer(TransformerConfig(vocab_size=vocab_size, style_mode=mode,
                                                  **overrides))
    if name == "J":
        return Judge(JudgeConfig(vocab_size=vocab_size, **overrides))
    raise ValueError(name)
