"""Huang's released DiT-XL with composer label rows, DiffFit / LoRA adapters and guided epsilon.

Label table after ``extend_label_table``::

    0 Maestro  1 Muscore  2 Pop  3 Schubert  4 Beethoven  5 Chopin  6 null

Upstream ``LabelEmbedder.token_drop`` maps dropped labels to index ``num_classes``; with
``num_classes=6`` that is row 6, so the null row stays last without patching upstream code.
Composer rows start as exact copies of the Maestro row, so an untrained composer model
reproduces the pretrained Maestro-conditioned model bit for bit.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from torch import nn

from . import upstream
from .common import resolve

XL_CKPT = "assets/huang_dit/ema_0.9999_1200000.pt"
XL_SHA256 = "96ce23edff262eee1f4090067fb7fefc69cfefa7b03f4931e10693b40ea86375"
XL_SCALE = 1.2465  # Huang's latent scale for this VAE (README); multiplicative like ours

MAESTRO, MUSCORE, POP, SCHUBERT, BEETHOVEN, CHOPIN = range(6)
NUM_CLASSES = 6
NULL = NUM_CLASSES
LABEL_NAMES = ["Maestro", "Muscore", "Pop", "Schubert", "Beethoven", "Chopin"]
COMPOSER_LABELS = (SCHUBERT, BEETHOVEN, CHOPIN)
CACHE_TO_LABEL = {0: SCHUBERT, 1: BEETHOVEN, 2: CHOPIN, 3: MAESTRO}  # cache composer_id -> XL label
TABLE_KEY = "y_embedder.embedding_table.weight"
METHODS = ("rows", "difffit", "lora")


def extend_label_table(old: torch.Tensor) -> torch.Tensor:
    """[Maestro, Muscore, Pop, null] (4, D) -> [Maestro, Muscore, Pop, Sch, Bee, Cho, null] (7, D)."""
    if old.ndim != 2 or old.shape[0] != 4:
        raise ValueError(f"expected the pretrained (4, D) label table, got {tuple(old.shape)}")
    return torch.cat([old[:3], old[0:1].repeat(3, 1), old[3:4]], dim=0).clone()


def build_xl(num_classes: int = NUM_CLASSES) -> nn.Module:
    return upstream.dit_module().DiTRotary_XL_8(
        input_size=(128, 16), in_channels=4, num_classes=num_classes, class_dropout_prob=0.1, learn_sigma=False)


def load_pretrained_state(path: str | Path | None = None) -> dict[str, torch.Tensor]:
    return torch.load(resolve(path or XL_CKPT), map_location="cpu", weights_only=True)


def composer_model(state: dict[str, torch.Tensor] | None = None,
                   builder: Callable[[int], nn.Module] = build_xl) -> nn.Module:
    """Pretrained net with the extended table, loaded strictly, in eval mode (no internal label dropout)."""
    state = dict(state if state is not None else load_pretrained_state())
    state[TABLE_KEY] = extend_label_table(state[TABLE_KEY])
    net = builder(NUM_CLASSES)
    net.load_state_dict(state, strict=True)
    return net.eval()


# --------------------------------------------------------------------------- adapters
class Scaled(nn.Module):
    """DiffFit scale factor: inner(x) * gamma, gamma initialised to 1 (identity at start)."""

    def __init__(self, inner: nn.Module, dim: int):
        super().__init__()
        self.inner = inner
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.inner(x) * self.gamma


class LoRALinear(nn.Module):
    """base(x) + scale * B(A(x)); B starts at zero (identity at start)."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 8.0):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(rank, base.in_features) / base.in_features ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


def add_difffit(net: nn.Module) -> None:
    for blk in net.blocks:
        d = blk.norm1.normalized_shape[0]
        blk.attn = Scaled(blk.attn, d)
        blk.mlp = Scaled(blk.mlp, d)


def add_lora(net: nn.Module, rank: int = 8) -> None:
    for blk in net.blocks:
        blk.attn.qkv = LoRALinear(blk.attn.qkv, rank)
        blk.attn.proj = LoRALinear(blk.attn.proj, rank)
        blk.mlp.fc1 = LoRALinear(blk.mlp.fc1, rank)
        blk.mlp.fc2 = LoRALinear(blk.mlp.fc2, rank)


def prepare(net: nn.Module, method: str) -> dict[str, list[nn.Parameter]]:
    """Freeze everything, add the method's adapters, unfreeze its parameters.

    Returns parameter groups {"rows": [...], "shared": [...]}. Only composer rows 3-5 of the
    label table can change: a gradient mask zeroes the other rows' gradients (with weight decay
    0, Adam then leaves them exactly unchanged).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if method == "difffit":
        add_difffit(net)
    elif method == "lora":
        add_lora(net)
    net.requires_grad_(False)
    table = net.y_embedder.embedding_table.weight
    table.requires_grad_(True)
    mask = torch.zeros(table.shape[0], 1)
    mask[list(COMPOSER_LABELS)] = 1.0
    table.register_hook(lambda g: g * mask.to(g.device, g.dtype))
    shared: list[nn.Parameter] = []
    for name, p in net.named_parameters():
        if name == TABLE_KEY:
            continue
        if (method == "difffit" and (name.endswith(".bias") or name.endswith(".gamma"))) or \
           (method == "lora" and (name.endswith(".A") or name.endswith(".B"))):
            p.requires_grad_(True)
            shared.append(p)
    return {"rows": [table], "shared": shared}


def trainable_names(net: nn.Module) -> list[str]:
    return [n for n, p in net.named_parameters() if p.requires_grad]


def load_finetuned(method: str, trainable: dict[str, torch.Tensor], state: dict | None = None) -> nn.Module:
    """Pretrained composer model + adapters + saved trainable tensors (every adapter key must be present)."""
    net = composer_model(state)
    prepare(net, method)
    expected = set(trainable_names(net))
    if set(trainable) != expected:
        raise RuntimeError(f"trainable keys differ: missing {sorted(expected - set(trainable))[:5]}, "
                           f"unexpected {sorted(set(trainable) - expected)[:5]}")
    params = dict(net.named_parameters())
    with torch.no_grad():
        for k, v in trainable.items():
            params[k].copy_(v)
    return net.requires_grad_(False).eval()


# --------------------------------------------------------------------------- epsilon models
class XLEps(nn.Module):
    """Plain conditional epsilon for our GaussianDiffusion (labels 0..5)."""

    num_classes = NUM_CLASSES

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, z, t, y):
        return self.net(z, t, y)


class GuidedEps(nn.Module):
    """eps = eps(base) + w * (eps(y) - eps(base)); base = Maestro. w = 1 is plain conditional."""

    num_classes = NUM_CLASSES

    def __init__(self, net: nn.Module, w: float, base: int = MAESTRO):
        super().__init__()
        self.net, self.w, self.base = net, float(w), int(base)

    def forward(self, z, t, y):
        if self.w == 1.0:
            return self.net(z, t, y)
        b = torch.full_like(y, self.base)
        e_y, e_b = self.net(torch.cat([z, z]), torch.cat([t, t]), torch.cat([y, b])).chunk(2)
        return e_b + self.w * (e_y - e_b)
