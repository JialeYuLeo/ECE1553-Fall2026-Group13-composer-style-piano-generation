"""Composer-dependent AdaLN scales and shifts for the melody and bass stages."""

from torch import nn

from hierarchical_diffusion.models.stages import STAGES
from hierarchical_diffusion.settings import LABELS

ADAPTED = ("melody", "bass")


class ComposerAdapter(nn.Module):
    """Wrap a frozen stage. The zero-initialised table leaves the neutral label unchanged."""

    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        _, _, d, depth = STAGES[base.stage]
        self.shape = (depth, 4, 1, d)
        self.style = nn.Embedding(len(LABELS), depth * 4 * d, padding_idx=0)
        nn.init.zeros_(self.style.weight)

    def forward(self, x, t, data):
        modulation = self.style(data["composer"]).view(len(x), *self.shape)
        return self.base(x, t, dict(data, modulation=modulation))
