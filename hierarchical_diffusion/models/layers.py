"""Building blocks shared by every network."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class Fields(nn.Module):
    """Sum one embedding per categorical field. The value -1 selects that field's mask token."""

    def __init__(self, sizes, d):
        super().__init__()
        offsets = torch.tensor([0] + [size + 1 for size in sizes[:-1]]).cumsum(0)
        self.register_buffer("offsets", offsets)
        self.table = nn.Embedding(sum(sizes) + len(sizes), d)
        nn.init.normal_(self.table.weight, std=0.25 / math.sqrt(len(sizes)))

    def forward(self, x):
        return self.table(x + 1 + self.offsets).sum(-2)


class Block(nn.Module):
    """Pre-norm Transformer block. `modulation` adds AdaLN-style scales and shifts."""

    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d))
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)
        )

    def forward(self, x, bias, modulation=None):
        b, n, d = x.shape
        if modulation is None:
            projected = self.qkv(x)
        else:
            attn_scale, attn_shift, ff_scale, ff_shift = modulation.unbind(1)
            projected = self.qkv[1](self.qkv[0](x) * (1 + attn_scale) + attn_shift)
        q, k, v = projected.view(b, n, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.out(a.transpose(1, 2).reshape(b, n, d))
        if modulation is None:
            return x + self.ff(x)
        y = self.ff[0](x) * (1 + ff_scale) + ff_shift
        return x + self.ff[3](self.ff[2](self.ff[1](y)))
