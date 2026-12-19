"""The four-stage cascade: structure, skeleton, melody and bass."""

import torch
from torch import nn

from hierarchical_diffusion.models.layers import Block, Fields
from hierarchical_diffusion.settings import OFF, PLAN, SKELETON

# Number of tokens, field sizes, model width and depth.
STAGES = {
    "structure": (16, PLAN, 96, 3),
    "skeleton": (32, SKELETON, 128, 4),
    "melody": (64, [90] * 4, 192, 6),
    "bass": (64, [90], 128, 4),
}
# Phrase-ending labels inferred from MAESTRO. Generation always uses "unspecified".
PHRASES = ("unspecified", "continue", "half-major", "full-major", "half-minor", "full-minor")


def anchors(skeleton):
    """Place each half-bar anchor pitch on the melody grid and leave the rest masked."""
    grid = skeleton.new_full((skeleton.size(0), skeleton.size(1), 8), -1)
    pitch = skeleton[:, :, 0:1]
    grid.scatter_(2, skeleton[:, :, 1:2], torch.where(pitch < OFF, pitch, -1))
    return grid.view(len(grid), -1, 4)


def targets(data, stage):
    """Return the clean tokens that a stage has to predict."""
    if stage in ("structure", "skeleton"):
        return data[stage]
    if stage == "melody":
        return data["duet"][:, 0].reshape(len(data["duet"]), -1, 4)
    return data["duet"][:, 1, ::4, None]


class StageDenoiser(nn.Module):
    """One stage of the cascade. Later stages read the finished output of earlier ones."""

    def __init__(self, stage):
        super().__init__()
        self.stage = stage
        n, sizes, d, depth = STAGES[stage]
        heads = d // 32
        self.sizes = sizes
        self.pos = nn.Parameter(torch.randn(1, n, d) * 0.04)
        self.register_buffer("idx", torch.arange(n))
        self.meter = nn.Embedding(4, d)
        nn.init.normal_(self.meter.weight, std=0.08)
        self.noise = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d * 2))
        self.rel = nn.Embedding(n * 2 - 1, heads)
        with torch.no_grad():
            distance = torch.arange(1 - n, n).abs()[:, None]
            self.rel.weight.copy_(-distance * torch.linspace(0, 0.65, heads))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        if stage == "melody":
            # Pack four sixteenth-note tokens into one vector per beat, then unpack them.
            self.embed = nn.Embedding(91, d // 2)
            self.pack = nn.Conv1d(d // 2, d, 4, stride=4)
            self.head = nn.Sequential(
                nn.ConvTranspose1d(d, d // 2, 4, stride=4), nn.GELU(), nn.Conv1d(d // 2, 90, 1)
            )
        else:
            self.embed = Fields(sizes, d)
            self.head = nn.Linear(d, sum(sizes))
        if stage != "structure":
            self.structure = Fields(PLAN, d)
        if stage == "melody":
            self.detail = Fields(SKELETON, d)
        if stage == "bass":
            self.detail = Fields([90] * 4, d)
        if stage != "structure":
            self.cross = nn.MultiheadAttention(d, heads, batch_first=True)
            self.cross_norm = nn.LayerNorm(d)
            self.copy_bias = nn.Parameter(torch.ones(heads))
        self.norm = nn.LayerNorm(d)

    def condition(self, z, data):
        return z

    def forward(self, x, t, data):
        if self.stage == "melody":
            raw = self.embed(x.reshape(len(x), -1) + 1)
            z = self.pack(raw.transpose(1, 2)).transpose(1, 2)
        else:
            z = self.embed(x)
        z = self.condition(z + self.pos + self.meter(self.idx % 4), data)
        delta = self.idx[:, None] - self.idx
        bias = self.rel(delta + len(self.idx) - 1).permute(2, 0, 1)
        if self.stage != "structure":
            per_bar = len(self.idx) // 16
            bar = self.idx // per_bar
            ctx = self.structure(data["structure"])[:, bar]
            if self.stage == "melody":
                ctx = ctx + self.detail(data["skeleton"])[:, self.idx // 2]
            if self.stage == "bass":
                ctx = ctx + self.detail(data["duet"][:, 0].reshape(len(x), -1, 4))
            # Attend more to the earlier bar that the plan marks as related.
            links = data["structure"][:, bar, -1, None]
            related = (links > 0) & (delta == links * per_bar)
            bias = bias[None] + related[:, None] * self.copy_bias[None, :, None, None]
            z = z + ctx
        scale, shift = self.noise(t[:, None, None]).chunk(2, -1)
        modulation = data.get("modulation")
        for i, block in enumerate(self.blocks):
            if i == 1 and self.stage != "structure":
                z = z + self.cross(self.cross_norm(z), ctx + self.pos, ctx, need_weights=False)[0]
            z = block(z, bias, None if modulation is None else modulation[:, i])
            z = z + 0.15 * (scale * z + shift)
        z = self.norm(z)
        if self.stage == "melody":
            y = self.head(z.transpose(1, 2)).transpose(1, 2).reshape(len(x), -1, 4, 90)
            return y.unbind(2)
        return self.head(z).split(self.sizes, -1)


class PhraseDenoiser(StageDenoiser):
    """Add a phrase-ending label and an optional composer prompt to a stage."""

    def __init__(self, stage):
        super().__init__(stage)
        n, sizes, d, _ = STAGES[stage]
        self.cue = nn.Embedding(len(PHRASES), d, padding_idx=0)
        self.position_gate = nn.Parameter(torch.zeros(n // 4, d))
        nn.init.normal_(self.cue.weight, std=0.12)
        with torch.no_grad():
            self.cue.weight[0].zero_()
        # A label-specific output bias for each location in the last two bars.
        self.landing = nn.Embedding(len(PHRASES), n // 8 * sum(sizes), padding_idx=0)
        nn.init.zeros_(self.landing.weight)

    def condition(self, z, data):
        k = len(self.position_gate)
        cue = self.cue(data["labels"])[:, None] * (1 + self.position_gate)
        z = torch.cat((z[:, :-k], z[:, -k:] + cue), dim=1)
        return z + data["prompt"][:, None] if "prompt" in data else z

    def forward(self, x, t, data):
        y = super().forward(x, t, data)
        k = x.size(1) // 8
        extra = self.landing(data["labels"]).reshape(len(x), k, -1).split(self.sizes, -1)
        return tuple(torch.cat((p[:, :-k], p[:, -k:] + q), dim=1) for p, q in zip(y, extra))
