"""MusicDiT-Small: Huang's ``DiTRotary`` instantiated small (spec §4-5), unmodified.

The adapter only validates inputs. Upstream ``DiTRotary.forward`` silently drops the
class embedding when ``y is None``; the spec requires a valid composer label, so
``MusicDiT.forward`` rejects missing or out-of-range labels and timesteps.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from . import upstream

LATENT_SHAPE = (4, 128, 16)  # channels, time, pitch


class MusicDiT(nn.Module):
    def __init__(self, model_cfg: dict[str, Any], num_timesteps: int = 1000):
        super().__init__()
        args = dict(model_cfg)
        args["input_size"] = tuple(args["input_size"])
        if args["class_dropout_prob"] != 0.0 or args["learn_sigma"]:
            raise ValueError("baseline requires class_dropout_prob=0 (no CFG) and learn_sigma=False")
        self.num_classes = int(args["num_classes"])
        self.num_timesteps = num_timesteps
        self.net = upstream.dit_module().DiTRotary(**args)

    def forward(self, z: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if y is None:
            raise ValueError("composer label y is required (no unconditional path in the baseline)")
        if tuple(z.shape[1:]) != LATENT_SHAPE:
            raise ValueError(f"expected latent [B,4,128,16], got {tuple(z.shape)}")
        if t.shape != (z.shape[0],) or y.shape != (z.shape[0],):
            raise ValueError("t and y must have shape (B,)")
        if t.dtype not in (torch.int64, torch.int32) or y.dtype not in (torch.int64, torch.int32):
            raise TypeError("t and y must be integer tensors")
        if y.device.type == "cpu":  # device tensors are range-checked on CPU by the caller (no sync)
            check_labels(y, self.num_classes)
            check_timesteps(t, self.num_timesteps)
        return self.net(z, t, y.long())


def check_labels(y: torch.Tensor, num_classes: int) -> None:
    if y.numel() and (int(y.min()) < 0 or int(y.max()) >= num_classes):
        raise ValueError(f"composer id out of range [0, {num_classes})")


def check_timesteps(t: torch.Tensor, num_timesteps: int) -> None:
    if t.numel() and (int(t.min()) < 0 or int(t.max()) >= num_timesteps):
        raise ValueError(f"timestep out of range [0, {num_timesteps})")


def build_model(cfg: dict[str, Any]) -> MusicDiT:
    return MusicDiT(cfg["model"], cfg["diffusion"]["num_timesteps"])


def trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_fused_attention(model: nn.Module, fused: bool) -> None:
    """Switch RotaryAttention between SDPA (fused) and the explicit softmax path."""
    for m in model.modules():
        if hasattr(m, "fused_attn") and hasattr(m, "rotary_emb"):
            m.fused_attn = fused


def raw_patchify(z: torch.Tensor) -> torch.Tensor:
    """[B,4,128,16] -> [B,256,32]: time-major tokens, 8 pitches x 4 channels per token."""
    return z.permute(0, 2, 3, 1).reshape(z.shape[0], 256, 32)


def raw_unpatchify(p: torch.Tensor) -> torch.Tensor:
    """[B,256,32] -> [B,4,128,16] (inverse of raw_patchify)."""
    return p.reshape(p.shape[0], 128, 16, 4).permute(0, 3, 1, 2)
