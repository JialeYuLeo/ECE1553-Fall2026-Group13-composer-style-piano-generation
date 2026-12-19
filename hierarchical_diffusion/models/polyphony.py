"""Masked diffusion of the extra left-hand notes around the sounding bass."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hierarchical_diffusion.models.layers import Block, Fields
from hierarchical_diffusion.settings import HOLD, LABELS, OFF


def sounding(line):
    """Replace HOLD symbols with the pitch that is still sounding, or OFF."""
    pos = np.arange(line.shape[-1])
    last = np.maximum.accumulate(np.where(line != HOLD, pos, 0), axis=-1)
    return np.minimum(np.take_along_axis(line, last, axis=-1), OFF)


def voicing_context(duet, harmony):
    """Build one input vector per eighth note from the finished melody, bass and chords."""
    melody, bass = duet.astype(int).transpose(1, 0, 2)
    low = sounding(bass)[:, ::2]
    top = sounding(melody)[:, ::2]
    interval = np.where((top < OFF) & (low < OFF), (top - low) % 12, 12)
    fields = [
        low,
        np.where(low < OFF, (low + 21) % 12, 12),
        top,
        interval,
        bass[:, ::2],
        melody[:, ::2],
        melody[:, 1::2],
        harmony.repeat(4, axis=1),
    ]
    return np.stack(fields, -1)


class PolyphonicBass(nn.Module):
    """Choose one voicing per eighth note: up to two pitch offsets and a shared duration."""

    def __init__(self, vocab, d=96, depth=3):
        super().__init__()
        self.register_buffer("vocab", torch.as_tensor(vocab).long())
        self.context = Fields([89, 13, 89, 13, 90, 90, 90, 7], d // 2)
        self.embed = nn.Embedding(len(vocab) + 1, d // 2)
        nn.init.normal_(self.embed.weight, std=0.22)
        self.meter = nn.Embedding(4, d)
        nn.init.normal_(self.meter.weight, std=0.1)
        self.time = nn.Linear(1, d)
        self.mod = nn.Embedding(len(LABELS), 4 * d * depth, padding_idx=0)
        nn.init.zeros_(self.mod.weight)
        self.blocks = nn.ModuleList([Block(d, 3) for _ in range(depth)])
        self.relative = nn.Embedding(65, 3)
        with torch.no_grad():
            distance = torch.arange(-32, 33).abs()[:, None]
            self.relative.weight.copy_(-distance * torch.tensor([0.0, 0.25, 1.0]))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d // 2, len(vocab))
        # Share evidence across voicings with the same interval or duration.
        self.attributes = nn.Linear(d // 2, 30 + 30 + 5)
        attr = [F.one_hot(self.vocab[:, j] % size, size) for j, size in enumerate([30, 30, 5])]
        self.register_buffer("attr", torch.cat(attr, 1).float())

    def forward(self, y, t, x, composer):
        b, n = y.shape
        beat = torch.arange(n // 2)
        # Each beat packs its two eighth notes into one vector.
        h = (self.context(x) + self.embed(y + 1)).reshape(b, n // 2, -1)
        h = h + self.meter(beat % 4) + self.time(t[:, None, None])
        bias = self.relative((beat[:, None] - beat).clamp(-32, 32) + 32).permute(2, 0, 1)
        mod = self.mod(composer).view(b, len(self.blocks), 4, 1, -1)
        for i, block in enumerate(self.blocks):
            h = block(h, bias, mod[:, i])
        z = self.norm(h).reshape(b, n, -1)
        return self.head(z) + self.attributes(z) @ self.attr.T
