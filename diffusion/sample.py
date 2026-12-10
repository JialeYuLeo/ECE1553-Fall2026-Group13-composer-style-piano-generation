"""Sampling and export (spec §7 "Decode and render").

noise (CPU-seeded per sample) -> EMA MusicDiT + DDIM-50 or DDPM-1000 -> z0_hat -> decode_clip with
the checkpoint's saved training-set scale -> upstream postprocess -> MIDI -> FluidSynth WAV.

Output directory holds ``<sample_id>.mid``, ``<sample_id>.wav`` and ``samples.jsonl`` (paths in it
are relative to that directory). The same seed gives the same initial noise for every composer, so
samples with equal seeds differ only by the composer label.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import torch

from .common import cfg_path, get_device, sha256_file, synchronize, write_json
from .diffusion import GaussianDiffusion
from .dit import build_model
from .render import fluidsynth_version, midi_to_wav, postprocess, roll_to_midi, write_midi
from .train import load_checkpoint
from .vae import decode_clip, load_vae


def slug(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def resolve_checkpoint(cfg, checkpoint: str | None) -> Path:
    checkpoint = checkpoint or cfg["sample"]["checkpoint"]
    if checkpoint in ("best", "latest"):
        path = cfg_path(cfg, "runs_dir") / cfg["train"]["run_name"] / "checkpoints" / f"{checkpoint}.pt"
    else:
        path = Path(checkpoint)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint {path} not found (train first, or pass --checkpoint PATH)")
    return path


def load_ema_model(ckpt_path: Path, device: torch.device):
    ck = load_checkpoint(ckpt_path)
    model = build_model(ck["config"])
    model.load_state_dict(ck["ema"])
    model.to(device).eval().requires_grad_(False)
    meta = {"checkpoint": str(ckpt_path), "checkpoint_sha256": sha256_file(ckpt_path), "step": ck["step"],
            "best_val_mse": ck["best_val_mse"], "latent_scale": ck["latent_scale"],
            "composer_map": ck["composer_map"], "provenance": ck["provenance"], "config": ck["config"]}
    return model, meta


@torch.no_grad()
def sample_latents(model, diffusion: GaussianDiffusion, composer: int, seeds: list[int], sampler: str,
                   batch_size: int) -> tuple[torch.Tensor, float]:
    out, t0 = [], time.perf_counter()
    for k in range(0, len(seeds), batch_size):
        chunk = seeds[k : k + batch_size]
        x_T = GaussianDiffusion.initial_noise(chunk)
        y = torch.full((len(chunk),), composer, dtype=torch.long)
        z = diffusion.sample(model, sampler, x_T, y, chunk)
        out.append(z.float().cpu())
    synchronize(diffusion.device)
    z = torch.cat(out)
    if not torch.isfinite(z).all():
        raise FloatingPointError("sampler produced non-finite latents")
    return z, time.perf_counter() - t0


def render_latents(z: torch.Tensor, scale: float, vae, cfg, out_dir: Path, ids: list[str], wav: bool,
                   device: torch.device) -> list[dict[str, Any]]:
    rcfg, fs = cfg["render"], cfg["data"]["fs"]
    x = decode_clip(z.to(device), vae, scale, cfg["vae"]["encode_microbatch"]).cpu()
    rolls = postprocess(x)  # uint8 [B,3,128,1024], channels-first
    sf = cfg_path(cfg, "soundfont")
    rows = []
    for k, sid in enumerate(ids):
        pm = roll_to_midi(rolls[k], fs)
        mid = write_midi(pm, out_dir / f"{sid}.mid")
        row = {"midi": mid.name, "notes": sum(len(i.notes) for i in pm.instruments),
               "latent_mean": round(float(z[k].mean()), 4), "latent_std": round(float(z[k].std()), 4)}
        if wav:
            info = midi_to_wav(mid, out_dir / f"{sid}.wav", sf, rcfg["sample_rate"], rcfg["gain"], 10.24)
            row.update({"wav": f"{sid}.wav", "wav_seconds": info["wav_seconds"], "wav_non_silent": info["non_silent"]})
        else:
            row["wav"] = None
        rows.append(row)
    return rows


def _merge_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    existing = []
    if path.exists():
        existing = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    new_ids = {r["sample_id"] for r in rows}
    merged = [r for r in existing if r["sample_id"] not in new_ids] + rows
    merged.sort(key=lambda r: (r["composer_id"], r["seed"], r["sampler"]))
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged))
    tmp.replace(path)


def default_out_dir(cfg, meta: dict[str, Any], sampler: str) -> Path:
    run = Path(meta["checkpoint"]).parent.parent.name
    return cfg_path(cfg, "outputs_dir") / "samples" / f"{run}_step{meta['step']:07d}_{sampler}"


def _generate(cfg, model, meta, vae, diffusion, composer: int, seeds: list[int], sampler: str,
              out_dir: Path, wav: bool, device: torch.device) -> list[dict[str, Any]]:
    classes = {c["id"]: c["name"] for c in meta["composer_map"]["classes"]}
    if composer not in classes:
        raise ValueError(f"composer id {composer} not in {classes}")
    name = classes[composer]
    z, secs = sample_latents(model, diffusion, composer, seeds, sampler, cfg["sample"]["batch_size"])
    ids = [f"c{composer}_{slug(name)}_s{seed:04d}_{sampler}" for seed in seeds]
    rendered = render_latents(z, meta["latent_scale"], vae, cfg, out_dir, ids, wav, device)
    rel_ckpt = Path(meta["checkpoint"])
    rows = []
    for sid, seed, r in zip(ids, seeds, rendered):
        rows.append({"sample_id": sid, "composer_id": composer, "composer_name": name, "seed": seed,
                     "sampler": sampler, "steps": GaussianDiffusion.sampler_steps(sampler),
                     "checkpoint": rel_ckpt.name, "checkpoint_step": meta["step"],
                     "checkpoint_sha256": meta["checkpoint_sha256"], "weights": "ema", **r,
                     "sampling_seconds_per_sample": round(secs / len(seeds), 3), "device": str(device)})
    return rows


def _setup(cfg, checkpoint, device_name):
    device = get_device(device_name or cfg["train"]["device"])
    ckpt = resolve_checkpoint(cfg, checkpoint)
    model, meta = load_ema_model(ckpt, device)
    vae, _ = load_vae(cfg, device)
    diffusion = GaussianDiffusion.from_config(meta["config"], device)
    return device, model, meta, vae, diffusion


def _write_info(cfg, out_dir: Path, meta: dict[str, Any], sampler: str) -> None:
    sf = cfg_path(cfg, "soundfont")
    write_json(out_dir / "export_info.json", {
        "checkpoint": meta["checkpoint"], "checkpoint_sha256": meta["checkpoint_sha256"], "step": meta["step"],
        "best_val_mse": meta["best_val_mse"], "latent_scale": meta["latent_scale"],
        "composer_map": meta["composer_map"], "provenance": meta["provenance"], "sampler": sampler,
        "ddim_eta": 0.0 if sampler == "ddim50" else None, "clip_denoised": False,
        "renderer": {"fluidsynth": fluidsynth_version(), "soundfont": sf.name,
                     "soundfont_license": "MIT (Frank Wen), see assets/soundfonts/FluidR3_GM.COPYING",
                     "sample_rate": cfg["render"]["sample_rate"], "gain": cfg["render"]["gain"],
                     "release_tail": "FluidSynth natural release after the 10.24 s clip end"},
    })


def progress_samples(cfg, ema, step: int, ckpt_path: Path, manifest: dict[str, Any], best_val: float | None,
                     out_dir: Path, device: torch.device, vae) -> dict[str, Any]:
    """In-training snapshot: EMA weights + DDIM-50 from fixed seeds for every composer class."""
    from .train import provenance

    meta = {"checkpoint": str(ckpt_path), "checkpoint_sha256": sha256_file(ckpt_path), "step": step,
            "best_val_mse": best_val, "latent_scale": manifest["scale"], "composer_map": manifest["composer_map"],
            "provenance": provenance(cfg, manifest), "config": cfg}
    diffusion = GaussianDiffusion.from_config(cfg, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in cfg["train"].get("sample_seeds", [0, 1])]
    rows = []
    for c in manifest["composer_map"]["classes"]:
        rows += _generate(cfg, ema, meta, vae, diffusion, c["id"], seeds, "ddim50", out_dir, True, device)
    _merge_jsonl(out_dir / "samples.jsonl", rows)
    _write_info(cfg, out_dir, meta, "ddim50")
    return {"dir": str(out_dir), "samples": len(rows), "notes_per_sample": [r["notes"] for r in rows],
            "non_silent": sum(bool(r["wav_non_silent"]) for r in rows)}


def generate(cfg, composer: int, seeds: list[int], sampler: str | None = None, checkpoint: str | None = None,
             out_dir: str | None = None, wav: bool = True, device_name: str | None = None) -> list[dict[str, Any]]:
    sampler = sampler or cfg["sample"]["sampler"]
    device, model, meta, vae, diffusion = _setup(cfg, checkpoint, device_name)
    out = Path(out_dir) if out_dir else default_out_dir(cfg, meta, sampler)
    out.mkdir(parents=True, exist_ok=True)
    rows = _generate(cfg, model, meta, vae, diffusion, composer, seeds, sampler, out, wav, device)
    _merge_jsonl(out / "samples.jsonl", rows)
    _write_info(cfg, out, meta, sampler)
    return rows


def export_all(cfg, seeds_per_composer: int | None = None, sampler: str | None = None,
               checkpoint: str | None = None, out_dir: str | None = None, device_name: str | None = None) -> Path:
    sampler = sampler or cfg["sample"]["sampler"]
    n = seeds_per_composer or cfg["sample"]["seeds_per_composer"]
    device, model, meta, vae, diffusion = _setup(cfg, checkpoint, device_name)
    out = Path(out_dir) if out_dir else default_out_dir(cfg, meta, sampler)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(n))
    for c in meta["composer_map"]["classes"]:
        rows = _generate(cfg, model, meta, vae, diffusion, c["id"], seeds, sampler, out, True, device)
        _merge_jsonl(out / "samples.jsonl", rows)
        print(f"{c['name']}: {len(rows)} samples", flush=True)
    _write_info(cfg, out, meta, sampler)
    return out / "samples.jsonl"


__all__ = ["generate", "export_all", "sample_latents", "render_latents", "load_ema_model"]
