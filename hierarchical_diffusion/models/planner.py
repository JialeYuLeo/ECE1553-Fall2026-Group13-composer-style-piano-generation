"""Masked diffusion over eight two-bar plans made of codebook entries."""

import torch
from torch import nn

from hierarchical_diffusion.codebook import SIZES
from hierarchical_diffusion.models.layers import Block, Fields
from hierarchical_diffusion.settings import LABELS


class Planner(nn.Module):
    """Predict five codes per two bars: a chord progression and four one-bar rhythms."""

    def __init__(self, d=96):
        super().__init__()
        self.input = Fields(SIZES, d)
        self.density = nn.Embedding(4, d, padding_idx=0)  # 0 = unspecified, then sparse to busy
        self.composer = nn.Embedding(len(LABELS), d, padding_idx=0)
        self.time = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.position = nn.Parameter(torch.randn(1, 8, d) * 0.04)
        self.relative = nn.Embedding(15, 3)
        self.layers = nn.ModuleList([Block(d, 3) for _ in range(3)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, sum(SIZES)))
        self.register_buffer("offset", torch.arange(8)[:, None] - torch.arange(8)[None, :] + 7)
        nn.init.normal_(self.composer.weight, std=0.09)
        nn.init.normal_(self.density.weight, std=0.09)
        with torch.no_grad():
            self.composer.weight[0].zero_()
            self.density.weight[0].zero_()

    def forward(self, x, t, density, composer):
        z = self.input(x) + self.position
        z = z + (self.time(t[:, None]) + self.density(density) + self.composer(composer))[:, None]
        bias = self.relative(self.offset).permute(2, 0, 1)
        for block in self.layers:
            z = block(z, bias)
        return self.head(z).split(SIZES, -1)
