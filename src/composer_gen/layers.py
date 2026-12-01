"""Shared building blocks: rotary embeddings, attention (flash via SDPA), blocks."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RotaryEmbedding(nn.Module):
    """RoPE (Su et al., 2021). Caches cos/sin up to `max_len` positions."""

    def __init__(self, head_dim: int, max_len: int, base: float = 10_000.0):
        super().__init__()
        assert head_dim % 2 == 0
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)                      # (L, hd/2)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """x: (B, H, T, hd). Rotates pairs (even, odd) by position offset..offset+T."""
        T = x.size(-2)
        cos = self.cos[offset:offset + T].to(x.dtype)
        sin = self.sin[offset:offset + T].to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2)


class KVCache:
    """Per-layer key/value cache for fast autoregressive generation."""

    def __init__(self, n_layers: int):
        self.k: list[torch.Tensor | None] = [None] * n_layers
        self.v: list[torch.Tensor | None] = [None] * n_layers

    @property
    def length(self) -> int:
        return 0 if self.k[0] is None else self.k[0].size(-2)


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, rope: RotaryEmbedding):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.rope = rope

    def forward(self, x, causal: bool, key_padding_mask=None, cache: KVCache | None = None,
                layer: int = 0):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        # Per-layer length: earlier layers have already appended this step's keys.
        offset = 0 if cache is None or cache.k[layer] is None else cache.k[layer].size(-2)
        q, k = self.rope(q, offset), self.rope(k, offset)

        if cache is not None:
            if cache.k[layer] is not None:
                k = torch.cat([cache.k[layer], k], dim=-2)
                v = torch.cat([cache.v[layer], v], dim=-2)
            cache.k[layer], cache.v[layer] = k, v

        attn_mask = None
        is_causal = causal
        if key_padding_mask is not None:            # (B, T) True = pad (judge only)
            attn_mask = ~key_padding_mask[:, None, None, :]
            is_causal = False
        elif cache is not None and offset > 0:
            # Decoding T new tokens against a longer cache: build an explicit mask.
            S = k.size(-2)
            attn_mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
            is_causal = False

        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    """Pre-norm transformer block."""

    def __init__(self, d_model, n_heads, mlp_ratio, dropout, rope):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = Attention(d_model, n_heads, dropout, rope)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(),
            nn.Linear(mlp_ratio * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, causal, key_padding_mask=None, cache=None, layer=0):
        x = x + self.drop(self.attn(self.ln1(x), causal, key_padding_mask, cache, layer))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x
