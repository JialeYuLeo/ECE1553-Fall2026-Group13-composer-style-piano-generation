"""Training, validation, checkpoints, benchmark and overfit check (spec §7).

* AdamW, constant LR, weight decay 0, grad-norm clip 1.0, EMA 0.999 after every optimizer step.
* No per-step host sync: the loss is accumulated on device and read every ``log_every`` steps.
* Validation uses EMA weights with fixed per-batch timestep/noise draws (seeded CPU generators).
* ``latest.pt`` is written atomically every ``ckpt_every`` steps and at the end; ``best.pt`` on a
  new lowest EMA validation MSE. Both hold raw + EMA weights, optimizer, step, sampler position,
  RNG states, config, composer map, latent scale and provenance. Resume restores all of them and
  refuses checkpoints whose cache/scale/composer map differ from the current cache.
"""
from __future__ import annotations

import copy
import csv
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from . import upstream
from .common import cfg_path, get_device, seed_everything, synchronize, write_json
from .dataset import LatentSplit, NaturalSampler, cache_dir_for, load_cache_manifest
from .diffusion import GaussianDiffusion
from .dit import MusicDiT, build_model, check_labels, trainable_parameters

CKPT_FORMAT = 1


# --------------------------------------------------------------------------- pieces
def assert_no_hidden_fallback(device: torch.device) -> None:
    if device.type == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") not in ("", "0"):
        raise RuntimeError("PYTORCH_ENABLE_MPS_FALLBACK is set: unsupported ops would silently run on CPU")


def make_optimizer(model: torch.nn.Module, cfg) -> torch.optim.Optimizer:
    t = cfg["train"]
    return torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])


def make_ema(model: torch.nn.Module) -> torch.nn.Module:
    return copy.deepcopy(model).eval().requires_grad_(False)


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for ema_p, p in zip(ema.parameters(), model.parameters()):
        ema_p.mul_(decay).add_(p, alpha=1 - decay)


def train_step(model, ema, opt, diffusion: GaussianDiffusion, z0, y, cfg) -> torch.Tensor:
    t = cfg["train"]
    i = torch.randint(0, diffusion.T, (z0.shape[0],), device=z0.device)
    eps = torch.randn_like(z0)
    loss = F.mse_loss(model(diffusion.q_sample(z0, i, eps), i, y), eps)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
    opt.step()
    ema_update(ema, model, t["ema_decay"])
    return loss.detach()


@torch.no_grad()
def validate(ema, diffusion: GaussianDiffusion, split: LatentSplit, cfg, device, max_windows=None) -> dict[str, Any]:
    """EMA denoising MSE with fixed draws: batch b uses CPU generator seeded val_seed + b."""
    t = cfg["train"]
    n = len(split) if max_windows is None else min(len(split), max_windows)
    bs = t["val_batch_size"]
    per_example = torch.empty(n)
    for b, start in enumerate(range(0, n, bs)):
        idx = torch.arange(start, min(start + bs, n))
        z0, y = split.batch(idx)
        g = torch.Generator().manual_seed(t["val_seed"] + b)
        i = torch.randint(0, diffusion.T, (len(idx),), generator=g)
        eps = torch.randn(z0.shape, generator=g)
        z0, y, i, eps = z0.to(device), y.to(device), i.to(device), eps.to(device)
        pred = ema(diffusion.q_sample(z0, i, eps), i, y)
        per_example[start : start + len(idx)] = ((pred - eps) ** 2).mean(dim=(1, 2, 3)).cpu()
    ys = split.y[:n]
    per_class = {int(c): round(float(per_example[ys == c].mean()), 6) for c in ys.unique()}
    return {"ema_val_mse": float(per_example.mean()), "ema_val_mse_per_class": per_class, "val_windows": n}


def provenance(cfg, manifest) -> dict[str, Any]:
    ident = manifest["identity"]
    return {"cache_id": manifest["cache_id"], "upstream_sha": upstream.UPSTREAM_SHA,
            "vae_ckpt_sha256": ident["vae_ckpt_sha256"], "preprocessing_version": ident["preprocessing_version"],
            "maestro_metadata_sha256": ident["maestro_metadata_sha256"], "seed": cfg["seed"], "torch": str(torch.__version__)}


def rng_state(device: torch.device) -> dict[str, Any]:
    s = {"torch_cpu": torch.get_rng_state()}
    if device.type == "mps":
        s["torch_mps"] = torch.mps.get_rng_state()
    return s


def set_rng_state(s: dict[str, Any], device: torch.device) -> None:
    torch.set_rng_state(s["torch_cpu"])
    if device.type == "mps" and "torch_mps" in s:
        torch.mps.set_rng_state(s["torch_mps"])


def save_checkpoint(path: Path, *, model, ema, opt, step, sampler, cfg, manifest, best_val, elapsed, device,
                    last_val=None) -> None:
    ckpt = {
        "format": CKPT_FORMAT, "step": step, "model": model.state_dict(), "ema": ema.state_dict(),
        "ema_decay": cfg["train"]["ema_decay"], "optimizer": opt.state_dict(), "config": cfg,
        "sampler": sampler.state(), "composer_map": manifest["composer_map"], "latent_scale": manifest["scale"],
        "provenance": provenance(cfg, manifest), "best_val_mse": best_val, "last_val": last_val,
        "elapsed_seconds": elapsed, "rng": rng_state(device), "trainable_parameters": trainable_parameters(model),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=True)


class MetricsLog:
    FIELDS = ["step", "kind", "train_mse", "train_mse_last", "ema_val_mse", "lr", "elapsed_s", "steps_per_s"]

    def __init__(self, run_dir: Path):
        self.jsonl = run_dir / "metrics.jsonl"
        self.csv = run_dir / "metrics.csv"
        if not self.csv.exists():
            with open(self.csv, "w", newline="") as f:
                csv.writer(f).writerow(self.FIELDS)

    def truncate_after(self, step: int) -> int:
        """Drop rows logged after ``step`` (written after the checkpoint a run resumes from)."""
        if not self.jsonl.exists():
            return 0
        rows = [json.loads(x) for x in self.jsonl.read_text().splitlines() if x.strip()]
        keep = [r for r in rows if r["step"] <= step]
        self.jsonl.write_text("".join(json.dumps(r) + "\n" for r in keep))
        with open(self.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.FIELDS)
            for r in keep:
                w.writerow([r.get(k, "") for k in self.FIELDS])
        return len(rows) - len(keep)

    def write(self, row: dict[str, Any]) -> None:
        with open(self.jsonl, "a") as f:
            f.write(json.dumps(row) + "\n")
        with open(self.csv, "a", newline="") as f:
            csv.writer(f).writerow([row.get(k, "") for k in self.FIELDS])


def snapshot_samples(cfg, ema, step, ckpt_path, manifest, best_val, run_dir, device, vae_holder) -> dict[str, Any]:
    """Progress samples without touching training state: the global RNG (consumed by VAE module
    construction) is saved and restored, so a run with snapshots is identical to one without."""
    from .sample import progress_samples
    from .vae import load_vae

    cpu_state = torch.get_rng_state()
    mps_state = torch.mps.get_rng_state() if device.type == "mps" else None
    try:
        if "vae" not in vae_holder:
            vae_holder["vae"], _ = load_vae(cfg, device)
        return progress_samples(cfg, ema, step, ckpt_path, manifest, best_val,
                                run_dir / "samples" / f"step_{step:07d}", device, vae_holder["vae"])
    finally:
        torch.set_rng_state(cpu_state)
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)


# --------------------------------------------------------------------------- train
def train(cfg, resume: str | None = None, max_steps: int | None = None, run_name: str | None = None,
          train_split: LatentSplit | None = None, val_split: LatentSplit | None = None,
          manifest: dict | None = None, run_dir: Path | None = None, quiet: bool = False) -> dict[str, Any]:
    t = cfg["train"]
    sample_steps = {int(s) for s in t.get("sample_at_steps") or []}
    if t["ckpt_every"] % t["log_every"] or t["val_every"] % t["log_every"] or any(s % t["log_every"] for s in sample_steps):
        raise ValueError("ckpt_every, val_every and sample_at_steps must be multiples of log_every (the loss is "
                         "checked for non-finite values at log steps, before any checkpoint is written)")
    device = get_device(t["device"])
    assert_no_hidden_fallback(device)
    if manifest is None:
        manifest = load_cache_manifest(cfg)
        train_split = LatentSplit(cache_dir_for(cfg), "train")
        val_split = LatentSplit(cache_dir_for(cfg), "validation")
    assert train_split is not None and val_split is not None
    check_labels(train_split.y, cfg["model"]["num_classes"])
    check_labels(val_split.y, cfg["model"]["num_classes"])
    run_dir = run_dir or cfg_path(cfg, "runs_dir") / (run_name or t["run_name"])
    ckpt_dir = run_dir / "checkpoints"
    total_steps = max_steps or t["max_steps"]

    diffusion = GaussianDiffusion.from_config(cfg, device)
    resume_path = None
    if resume:
        resume_path = ckpt_dir / "latest.pt" if resume == "latest" else Path(resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"resume checkpoint {resume_path} not found")
    if resume_path:
        ck = load_checkpoint(resume_path)
        for key, cur in (("latent_scale", manifest["scale"]), ("composer_map", manifest["composer_map"])):
            if ck[key] != cur:
                raise RuntimeError(f"checkpoint {key} differs from the current cache; refusing to resume")
        if ck["provenance"]["cache_id"] != manifest["cache_id"]:
            raise RuntimeError("checkpoint was trained on a different latent cache; refusing to resume")
        model = build_model(ck["config"]).to(device)
        model.load_state_dict(ck["model"])
        ema = make_ema(model)
        ema.load_state_dict(ck["ema"])
        opt = make_optimizer(model, ck["config"])
        opt.load_state_dict(ck["optimizer"])
        step, best_val, elapsed0 = ck["step"], ck["best_val_mse"], ck["elapsed_seconds"]
        sampler = NaturalSampler(len(train_split), t["batch_size"], **ck["sampler"])
        set_rng_state(ck["rng"], device)
        last_val = ck.get("last_val")
    else:
        if (ckpt_dir / "latest.pt").exists():
            raise RuntimeError(f"{ckpt_dir}/latest.pt exists; pass --resume latest or choose another --run-name")
        seed_everything(cfg["seed"])
        model = build_model(cfg).to(device)
        ema = make_ema(model)  # frozen copy of the initial raw weights, before the first step
        opt = make_optimizer(model, cfg)
        step, best_val, elapsed0, last_val = 0, None, 0.0, None
        sampler = NaturalSampler(len(train_split), t["batch_size"], seed=cfg["seed"])
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / "run_info.json", {
            "config": cfg, "provenance": provenance(cfg, manifest), "latent_scale": manifest["scale"],
            "composer_map": manifest["composer_map"], "trainable_parameters": trainable_parameters(model),
            "train_windows": len(train_split), "val_windows": len(val_split), "device": str(device)})
    log = MetricsLog(run_dir)
    if resume_path:
        dropped = log.truncate_after(step)
        if dropped and not quiet:
            print(f"resumed at step {step}; dropped {dropped} log rows written after that checkpoint", flush=True)
    model.train()

    def checkpoint(path: Path) -> None:
        save_checkpoint(path, model=model, ema=ema, opt=opt, step=step, sampler=sampler, cfg=cfg, manifest=manifest,
                        best_val=best_val, elapsed=elapsed0 + time.time() - t_start, device=device, last_val=last_val)

    vae_holder: dict[str, Any] = {}
    t_start = time.time()
    t_log, step_log = time.time(), step
    acc = torch.zeros((), device=device)
    n_acc = 0
    it = iter(sampler)
    while step < total_steps:
        z0, y = train_split.batch(next(it))
        z0 = z0.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        loss = train_step(model, ema, opt, diffusion, z0, y, cfg)
        acc += loss
        n_acc += 1
        step += 1
        if step % t["log_every"] == 0 or step == total_steps:
            mean_loss = float(acc) / n_acc
            last = float(loss)
            if not (mean_loss == mean_loss and abs(mean_loss) != float("inf")):
                raise FloatingPointError(f"non-finite training loss at step {step}; last checkpoint kept")
            now = time.time()
            row = {"step": step, "kind": "train", "train_mse": round(mean_loss, 6), "train_mse_last": round(last, 6),
                   "lr": opt.param_groups[0]["lr"], "elapsed_s": round(elapsed0 + now - t_start, 1),
                   "steps_per_s": round((step - step_log) / (now - t_log), 2)}
            log.write(row)
            if not quiet:
                print(json.dumps(row), flush=True)
            acc.zero_()
            n_acc, t_log, step_log = 0, now, step
        if step % t["val_every"] == 0 or step == total_steps:
            v = validate(ema, diffusion, val_split, cfg, device, t.get("val_max_windows"))
            last_val = v
            row = {"step": step, "kind": "val", "ema_val_mse": round(v["ema_val_mse"], 6),
                   "elapsed_s": round(elapsed0 + time.time() - t_start, 1), **{"per_class": v["ema_val_mse_per_class"]}}
            log.write(row)
            if not quiet:
                print(json.dumps(row), flush=True)
            if best_val is None or v["ema_val_mse"] < best_val:
                best_val = v["ema_val_mse"]
                checkpoint(ckpt_dir / "best.pt")
        if step in sample_steps:
            snap = ckpt_dir / f"step_{step:07d}.pt"
            checkpoint(snap)
            t_s = time.time()
            try:
                res = snapshot_samples(cfg, ema, step, snap, manifest, best_val, run_dir, device, vae_holder)
                row = {"step": step, "kind": "samples", "seconds": round(time.time() - t_s, 1), **res}
            except Exception as e:  # listening aid only: report loudly, keep training
                row = {"step": step, "kind": "samples_error", "error": f"{type(e).__name__}: {e}"}
            log.write(row)
            if not quiet or row["kind"] == "samples_error":
                print(json.dumps(row), flush=True)
            t_log = time.time()  # keep steps_per_s about training only
        if step % t["ckpt_every"] == 0 or step == total_steps:
            checkpoint(ckpt_dir / "latest.pt")
    return {"run_dir": str(run_dir), "step": step, "best_val_mse": best_val, "last_val": last_val}


# --------------------------------------------------------------------------- benchmark / overfit
def benchmark(cfg, warmup: int = 20, steps: int = 200, batch_size: int | None = None,
              device_name: str = "mps", write: bool = True) -> dict[str, Any]:
    device = get_device(device_name)
    assert_no_hidden_fallback(device)
    bs = batch_size or cfg["train"]["batch_size"]
    manifest = load_cache_manifest(cfg)
    split = LatentSplit(cache_dir_for(cfg), "train")  # in RAM, as in train()
    seed_everything(cfg["seed"])
    model = build_model(cfg).to(device)
    ema, opt = make_ema(model), make_optimizer(model, cfg)
    diffusion = GaussianDiffusion.from_config(cfg, device)
    sampler = iter(NaturalSampler(len(split), bs, seed=cfg["seed"]))
    on_device = {p.device.type for p in model.parameters()} | {p.device.type for p in ema.parameters()}

    def one():
        z0, y = split.batch(next(sampler))
        return train_step(model, ema, opt, diffusion, z0.to(device), y.to(device), cfg)

    for _ in range(warmup):
        one()
    synchronize(device)
    times = []
    wall0 = time.perf_counter()
    for _ in range(steps):
        synchronize(device)
        t0 = time.perf_counter()
        loss = one()
        synchronize(device)
        times.append(time.perf_counter() - t0)
    wall = time.perf_counter() - wall0
    med = statistics.median(times)
    out = {
        "device": str(device), "parameter_devices": sorted(on_device), "batch_size": bs, "warmup_steps": warmup,
        "measured_steps": steps, "median_step_ms": round(med * 1000, 2), "mean_step_ms": round(statistics.mean(times) * 1000, 2),
        "p90_step_ms": round(sorted(times)[int(0.9 * len(times)) - 1] * 1000, 2), "wall_seconds": round(wall, 2),
        "steps_per_second_median": round(1 / med, 2), "samples_per_second_median": round(bs / med, 1),
        "final_loss": round(float(loss), 5), "torch": str(torch.__version__), "cache_id": manifest["cache_id"],
        "trainable_parameters": trainable_parameters(model),
    }
    if device.type == "mps":
        out["mps_current_allocated_gib"] = round(torch.mps.current_allocated_memory() / 2**30, 3)
        out["mps_driver_allocated_gib"] = round(torch.mps.driver_allocated_memory() / 2**30, 3)
    if write:
        write_json(cfg_path(cfg, "outputs_dir") / "phase2" / f"benchmark_{device.type}_bs{bs}.json", out)
    return out


def overfit_check(cfg, steps: int = 300, batch_size: int = 8, device_name: str = "mps",
                  write: bool = True) -> dict[str, Any]:
    """Fixed tiny batch of real latents, fixed timesteps and noise: loss must fall well below its start."""
    device = get_device(device_name)
    assert_no_hidden_fallback(device)
    manifest = load_cache_manifest(cfg)
    split = LatentSplit(cache_dir_for(cfg), "train", mmap=True)
    g = torch.Generator().manual_seed(cfg["seed"])
    idx = torch.randperm(len(split), generator=g)[:batch_size].sort().values
    z0, y = split.batch(idx)
    i = torch.randint(0, cfg["diffusion"]["num_timesteps"], (batch_size,), generator=g)
    eps = torch.randn(z0.shape, generator=g)
    z0, y, i, eps = z0.to(device), y.to(device), i.to(device), eps.to(device)
    seed_everything(cfg["seed"])
    model = build_model(cfg).to(device)
    ema, opt = make_ema(model), make_optimizer(model, cfg)
    diffusion = GaussianDiffusion.from_config(cfg, device)
    init = {n: p.detach().clone() for n, p in model.named_parameters()}
    zt = diffusion.q_sample(z0, i, eps)
    losses, grad_log = [], []
    cond = {"y_embedding": "net.y_embedder.embedding_table.weight", "t_mlp0": "net.t_embedder.mlp.0.weight",
            "block0_adaLN": "net.blocks.0.adaLN_modulation.1.weight", "final_linear": "net.final_layer.linear.weight"}
    params = dict(model.named_parameters())
    for s in range(1, steps + 1):
        loss = F.mse_loss(model(zt, i, y), eps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if s in (1, 2, 5):
            grad_log.append({"step": s, **{k: (None if params[n].grad is None else round(float(params[n].grad.norm()), 8))
                                           for k, n in cond.items()},
                             "all_finite": all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)})
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
        opt.step()
        ema_update(ema, model, cfg["train"]["ema_decay"])
        losses.append(float(loss.detach()))
    changed = {n: bool((p.detach() - init[n]).abs().max() > 0) for n, p in model.named_parameters() if p.requires_grad}
    ema_moved = any(not torch.equal(e, init[n]) for (n, _), e in zip(model.named_parameters(), ema.parameters()))
    after5 = grad_log[-1]
    out = {
        "device": str(device), "batch_size": batch_size, "steps": steps, "window_indices": idx.tolist(),
        "timesteps": i.cpu().tolist(), "initial_loss": round(losses[0], 5), "final_loss": round(losses[-1], 5),
        "min_loss": round(min(losses), 5), "loss_ratio_final_over_initial": round(losses[-1] / losses[0], 4),
        "grad_norms": grad_log, "trainable_tensors": len(changed), "tensors_updated": sum(changed.values()),
        "not_updated": [n for n, c in changed.items() if not c], "ema_moved": ema_moved,
        "vae_in_optimizer": False, "cache_id": manifest["cache_id"], "losses": [round(x, 5) for x in losses],
        "criterion": "final loss < 0.5 x initial, finite; all trainable tensors updated; conditioning grads nonzero by step 5",
    }
    out["passed"] = bool(
        losses[-1] < 0.5 * losses[0] and all(x == x for x in losses) and not out["not_updated"]
        and after5["y_embedding"] and after5["t_mlp0"] and after5["all_finite"]
    )
    if write:
        write_json(cfg_path(cfg, "outputs_dir") / "phase2" / "overfit.json", out)
    return out


__all__ = ["train", "benchmark", "overfit_check", "validate", "ema_update", "train_step", "load_checkpoint",
           "save_checkpoint", "MusicDiT"]
