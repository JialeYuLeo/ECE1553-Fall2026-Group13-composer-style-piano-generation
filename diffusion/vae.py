"""Frozen pretrained KL VAE (Huang's all-onset model) and clip encode/decode (spec §3, §7).

* Architecture: upstream ``AutoencoderKL`` + ``f8-all-onset.yaml``; the training loss is
  replaced by ``nn.Identity`` (it is never used and would download LPIPS/VGG weights).
* Weights: ``epoch_14.ckpt`` is verified by SHA256, its state_dict compared key by key
  against the model (missing / unexpected keys are recorded), and the VAE tensors are
  saved once as a tensors-only file. Every later load is ``weights_only=True`` and
  ``strict=True`` from that file.
* Encoding uses the posterior *mode* (mean), never a sample.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from . import upstream
from .common import cfg_path, read_json, sha256_file, write_json

VAE_PREFIXES = ("encoder.", "decoder.", "quant_conv.", "post_quant_conv.")
NUM_SEGMENTS = 8
SEG = 128


def build_vae() -> torch.nn.Module:
    """Upstream AutoencoderKL with the upstream YAML; loss replaced by nn.Identity."""
    conf = OmegaConf.load(upstream.VAE_CONFIG_PATH)
    params = OmegaConf.to_container(conf.model.params, resolve=True)
    assert conf.model.target == "taming.models.klvae_pedal.AutoencoderKL", conf.model.target
    params["lossconfig"] = {"target": "torch.nn.Identity"}
    return upstream.autoencoder_kl_class()(**params)


class _Inert:
    """Stand-in for a pickled training-only object; stores nothing executable."""

    def __setstate__(self, state: Any) -> None:
        self.__dict__["_state_type"] = type(state).__name__


# Non-tensor globals found in epoch_14.ckpt by torch.serialization.get_unsafe_globals_in_checkpoint.
_INERT_GLOBALS = (
    "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint",
    "taming.lr_scheduler.LambdaWarmUpCosineScheduler",
)


def _safe_load_lightning_ckpt(path: Path) -> tuple[dict[str, Any], list[str]]:
    """``torch.load(weights_only=True)`` of a Lightning checkpoint without Lightning.

    numpy scalar/dtype types are allowlisted as themselves; Lightning/taming training
    objects (callback and LR-scheduler entries) are mapped to inert stand-ins. Any
    other non-tensor global makes the load fail instead of being unpickled.
    """
    import numpy as np

    found = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    known = set(_INERT_GLOBALS) | {"numpy.core.multiarray.scalar", "numpy.dtype"}
    unknown = [g for g in found if g not in known and not g.startswith("numpy.dtypes.")]
    if unknown:
        raise RuntimeError(f"checkpoint references unexpected globals {unknown}; refusing to load")
    allow: list[Any] = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype]
    allow += [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith("DType")]
    allow += [(type(g.rsplit(".", 1)[1], (_Inert,), {}), g) for g in _INERT_GLOBALS]
    with torch.serialization.safe_globals(allow):
        return torch.load(path, map_location="cpu", weights_only=True), found


def extract_vae_weights(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify epoch_14.ckpt, report keys, and write the tensors-only VAE weights file."""
    ckpt_path = cfg_path(cfg, "vae_ckpt")
    out_path = cfg_path(cfg, "vae_weights")
    expected = cfg["assets"]["vae_ckpt"]["sha256"]
    digest = sha256_file(ckpt_path)
    if digest != expected:
        raise RuntimeError(f"{ckpt_path} SHA256 {digest} != expected {expected}")
    info: dict[str, Any] = {"checkpoint": ckpt_path.name, "sha256": digest, "size_bytes": ckpt_path.stat().st_size}
    ckpt, info["non_tensor_globals"] = _safe_load_lightning_ckpt(ckpt_path)
    info["load_mode"] = "weights_only=True with inert stand-ins for Lightning training objects"
    info["checkpoint_top_level_keys"] = sorted(str(k) for k in ckpt.keys())
    for k in ("epoch", "global_step"):
        if k in ckpt:
            info[k] = int(ckpt[k])
    sd = ckpt["state_dict"]

    model = build_vae()
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(sd.keys())
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)
    info["model_keys"] = len(model_keys)
    info["checkpoint_keys"] = len(ckpt_keys)
    info["missing_keys"] = missing
    info["unexpected_keys_count"] = len(unexpected)
    info["unexpected_key_prefixes"] = sorted({k.split(".")[0] + "." + k.split(".")[1] for k in unexpected})
    if missing:
        raise RuntimeError(f"checkpoint is missing {len(missing)} VAE keys, e.g. {missing[:5]}")
    if any(not k.startswith("loss.") for k in unexpected):
        raise RuntimeError(f"unexpected non-loss keys: {[k for k in unexpected if not k.startswith('loss.')][:5]}")
    shape_bad = [k for k in model_keys if model.state_dict()[k].shape != sd[k].shape]
    if shape_bad:
        raise RuntimeError(f"shape mismatch for {shape_bad[:5]}")
    if not all(any(k.startswith(p) for p in VAE_PREFIXES) for k in model_keys):
        raise RuntimeError("model has keys outside encoder/decoder/quant convs")

    weights = {k: sd[k].clone().contiguous() for k in sorted(model_keys)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": weights, "source_sha256": digest, "upstream_sha": upstream.UPSTREAM_SHA}, out_path)
    info["weights_file"] = out_path.name
    info["weights_file_sha256"] = sha256_file(out_path)
    info["vae_parameters"] = int(sum(v.numel() for v in weights.values()))
    write_json(out_path.with_suffix(".json"), info)
    return info


def load_vae(cfg: dict[str, Any], device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Frozen VAE in eval mode on ``device`` plus its provenance/key report."""
    w_path = cfg_path(cfg, "vae_weights")
    if not w_path.exists():
        extract_vae_weights(cfg)
    report = read_json(w_path.with_suffix(".json"))
    blob = torch.load(w_path, map_location="cpu", weights_only=True)
    if blob["source_sha256"] != cfg["assets"]["vae_ckpt"]["sha256"]:
        raise RuntimeError("VAE weights file was extracted from a different checkpoint; delete it and re-run")
    vae = build_vae()
    vae.load_state_dict(blob["state_dict"], strict=True)
    vae.eval().requires_grad_(False).to(device)
    report["device"] = str(device)
    report["trainable_parameters"] = sum(p.numel() for p in vae.parameters() if p.requires_grad)
    report["training_mode"] = vae.training
    return vae, report


def _check_roll(x: torch.Tensor) -> None:
    if x.ndim != 4 or tuple(x.shape[1:]) != (3, 128, NUM_SEGMENTS * SEG):
        raise ValueError(f"expected normalized roll [B,3,128,1024], got {tuple(x.shape)}")


@torch.no_grad()
def encode_segments(segments: torch.Tensor, vae: torch.nn.Module, microbatch: int = 64) -> torch.Tensor:
    """Posterior mode of [N,3,128,128] segments -> [N,4,16,16] (unscaled)."""
    outs = [vae.encode(segments[i : i + microbatch], range_fix=False).mode() for i in range(0, len(segments), microbatch)]
    return torch.cat(outs, dim=0)


@torch.no_grad()
def encode_clip(x: torch.Tensor, vae: torch.nn.Module, microbatch: int = 64) -> torch.Tensor:
    """Normalized roll [B,3,128,1024] -> unscaled latent [B,4,128,16] (channels, time, pitch)."""
    _check_roll(x)
    segments = torch.cat(x.chunk(NUM_SEGMENTS, dim=-1), dim=0)  # [8B,3,128,128] segment-major
    u = encode_segments(segments, vae, microbatch)  # [8B,4,16,16]
    u = torch.cat(u.chunk(NUM_SEGMENTS, dim=0), dim=-1)  # [B,4,16,128]
    return u.transpose(-1, -2).contiguous()  # [B,4,128,16]


@torch.no_grad()
def decode_clip(z: torch.Tensor, vae: torch.nn.Module, saved_scale: float, microbatch: int = 64) -> torch.Tensor:
    """Scaled latent [B,4,128,16] -> continuous normalized roll [B,3,128,1024].

    Output is before background thresholding, integer conversion or MIDI post-processing.
    """
    if z.ndim != 4 or tuple(z.shape[1:]) != (4, 128, 16):
        raise ValueError(f"expected latent [B,4,128,16], got {tuple(z.shape)}")
    u = (z / saved_scale).transpose(-1, -2).contiguous()  # [B,4,16,128], time last
    seg = torch.cat(u.chunk(NUM_SEGMENTS, dim=-1), dim=0)  # [8B,4,16,16]
    x = torch.cat([vae.decode(seg[i : i + microbatch]) for i in range(0, len(seg), microbatch)], dim=0)
    return torch.cat(x.chunk(NUM_SEGMENTS, dim=0), dim=-1)  # [B,3,128,1024]


def time_it(fn, *args, device: torch.device | None = None, **kwargs):
    from .common import synchronize

    if device is not None:
        synchronize(device)
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    if device is not None:
        synchronize(device)
    return out, time.perf_counter() - t0


__all__ = ["build_vae", "extract_vae_weights", "load_vae", "encode_segments", "encode_clip", "decode_clip", "Path"]
