"""A small network that corrects the melody and bass logits of the frozen cascade."""

import torch
import torch.nn.functional as F
from torch import nn

from hierarchical_diffusion.models.layers import Block, Fields
from hierarchical_diffusion.settings import LABELS, OFF, PLAN, SKELETON

CLUSTERS = 48  # two-beat pitch-class histograms, see data/targets.py


def neighbours(line):
    """Return the nearest visible note on each side of every position, or -1."""
    valid = (line >= 0) & (line < OFF)
    ix = torch.arange(line.size(1))
    left = torch.where(valid, ix, -1).cummax(1).values
    right = torch.where(valid, ix, len(ix)).flip(1).cummin(1).values.flip(1)
    before = line.gather(1, left.clamp_min(0)).masked_fill(left < 0, -1)
    after = line.gather(1, right.clamp_max(len(ix) - 1)).masked_fill(right == len(ix), -1)
    return before, after


def context(noisy, data, bass):
    """Stack four melody slots and one bass slot per beat. The melody stage sees no bass."""
    grid = noisy.new_full((len(noisy), 64, 5), -1)
    if bass:
        grid[:, :, :4] = data["duet"][:, 0].reshape(-1, 64, 4)
        grid[:, :, 4:] = noisy
    else:
        grid[:, :, :4] = noisy
    return grid


class Residual(nn.Module):
    """Sum four logit corrections: timing, harmony, melodic motion and memory."""

    def __init__(self, d=96):
        super().__init__()
        self.note = Fields([90] * 5, d)
        self.plan = Fields(PLAN, d)
        self.skel = Fields(SKELETON, d)
        self.time = nn.Linear(1, d)
        self.role = nn.Embedding(2, d)
        self.position = nn.Parameter(torch.randn(1, 64, d) * 0.025)
        self.rel = nn.Embedding(127, 3)
        nn.init.zeros_(self.rel.weight)
        self.blocks = nn.ModuleList([Block(d, 3) for _ in range(3)])
        self.norm = nn.LayerNorm(d)
        self.rhythm = nn.Linear(d, 243)  # 3 states (release, hold, attack) in 5 slots
        self.color = nn.Linear(d, CLUSTERS)
        self.rhythm_readout = nn.Linear(243, 15, bias=False)
        self.color_readout = nn.Linear(CLUSTERS, 24, bias=False)
        self.memory = nn.Linear(d, 64)
        self.strength = nn.Linear(d, 5)
        self.interval = nn.Parameter(torch.zeros(2, 3, 175))
        self.register_buffer("pitches", torch.arange(88))
        pos = torch.arange(64)
        self.register_buffer("offset", pos[:, None] - pos[None, :] + 63)
        self.register_buffer("states", torch.tensor([2] * 88 + [0, 1]))

    def enable_style(self):
        """Add composer embeddings. They start at zero, so predictions do not change."""
        self.style = nn.Embedding(len(LABELS), self.position.size(-1), padding_idx=0)
        nn.init.zeros_(self.style.weight)

    def motion(self, x, bass):
        b = len(x)
        line = x[:, :, 4] if bass else x[:, :, :4].reshape(b, -1)
        refs = list(neighbours(line))
        if bass:
            refs.append(neighbours(x[:, :, :4].reshape(b, -1))[0][:, ::4])
        score = 0.0
        for j, ref in enumerate(refs):
            idx = (self.pitches - ref.unsqueeze(-1) + 87).clamp(0, 174)
            score = score + self.interval[int(bass), j][idx] * (ref >= 0).unsqueeze(-1)
        return score.reshape(b, 64, -1, 88)

    def forward(self, x, t, data, bass):
        b = len(x)
        slots = slice(4, 5) if bass else slice(0, 4)
        z = (
            self.note(x)
            + self.plan(data["structure"]).repeat_interleave(4, 1)
            + self.skel(data["skeleton"]).repeat_interleave(2, 1)
            + self.position
            + self.role.weight[int(bass)]
            + self.time(t[:, None, None])
        )
        if hasattr(self, "style"):
            z = z + self.style(data["composer"])[:, None]
        bias = self.rel(self.offset).permute(2, 0, 1)
        for block in self.blocks:
            z = block(z, bias)
        z = self.norm(z)
        # The true rhythm and harmony classes only appear in the loss, never as inputs.
        rhythm = self.rhythm(z)
        harmony = self.color(z.view(b, 32, 2, -1).mean(2))
        timing = self.rhythm_readout(rhythm.softmax(-1)).view(b, 64, 5, 3)[:, :, slots]
        timing = timing.index_select(-1, self.states)
        color = self.color_readout(harmony.softmax(-1)).view(b, 32, 2, 12)[:, :, int(bass)]
        color = color.repeat_interleave(2, 1).index_select(-1, (self.pitches + 21) % 12)
        color = color[:, :, None].expand(-1, -1, timing.size(2), -1)
        # Attention over all beats votes for symbols that are already visible there.
        q, k = self.memory(z).chunk(2, -1)
        attention = (q @ k.transpose(1, 2) / 32**0.5).softmax(-1)
        key = x[:, :, slots].transpose(1, 2)[:, :, None, :].expand(-1, -1, 64, -1) + 1
        votes = z.new_zeros(b, key.size(1), 64, 91)
        votes.scatter_add_(-1, key, attention[:, None].expand_as(key))
        memory = votes[:, :, :, 1:].transpose(1, 2) * self.strength(z)[:, :, slots, None]
        correction = timing + F.pad(color, (0, 2)) + F.pad(self.motion(x, bass), (0, 2)) + memory
        return correction, rhythm, harmony
