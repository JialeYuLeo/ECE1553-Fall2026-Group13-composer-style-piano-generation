"""Training loop shared by A, B, C, D and J.

Loaders yield dicts:
  generators: {"tokens": (B,T), "style_id": (B,) optional, "style_vec": (B,D) optional}
  judge:      {"tokens": (B,T<=512), "labels": (B,)}
"""
from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .models import Judge


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class TrainConfig:
    lr: float = 3e-4
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    warmup_steps: int = 500
    max_steps: int = 50_000
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 500
    eval_batches: int = 50
    patience: int = 5               # evals without improvement before stopping
    ckpt_path: str = "checkpoints/model.pt"
    log_every: int = 50
    amp: bool = True                # mixed precision on CUDA (fp16 + GradScaler, or bf16)


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warm-up, then cosine decay to min_lr_ratio * lr."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    t = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t)))


def make_optimizer(model: torch.nn.Module, cfg: TrainConfig):
    """No weight decay on biases, norms and embeddings."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 and "emb" not in n else no_decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=cfg.lr, betas=cfg.betas)


def _to(batch: dict, device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


def _loss(model, batch):
    if isinstance(model, Judge):
        return model.loss(batch["tokens"], batch["labels"])
    return model.loss(batch["tokens"], batch.get("style_id"), batch.get("style_vec"),
                      batch.get("loss_mask"))


def autocast(device, enabled=True):
    """bf16 where supported (A100/L4), else fp16 (T4). No-op off CUDA."""
    if device.type != "cuda" or not enabled:
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast("cuda", dtype=dtype)


@torch.no_grad()
def evaluate(model, loader, device, max_batches: int) -> dict:
    model.eval()
    total, n, correct, seen = 0.0, 0, 0, 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = _to(batch, device)
        with autocast(device):
            total += _loss(model, batch).item()
            n += 1
            if isinstance(model, Judge):
                correct += (model(batch["tokens"]).argmax(-1) == batch["labels"]).sum().item()
                seen += batch["labels"].numel()
    model.train()
    out = {"val_loss": total / max(1, n)}
    if seen:
        out["val_acc"] = correct / seen
    return out


def train(model, train_loader, val_loader, cfg: TrainConfig, device=None,
          resume_path: str | None = None) -> dict:
    """resume_path (v3): if given, the full training state (weights, optimizer, step, best
    loss, history) is saved there at every evaluation, and training resumes from it after
    a disconnect instead of restarting. The best checkpoint still goes to cfg.ckpt_path."""
    device = device or pick_device()
    model.to(device).train()
    opt = make_optimizer(model, cfg)
    use_scaler = (device.type == "cuda" and cfg.amp and not torch.cuda.is_bf16_supported())
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    checkpoint = Path(cfg.ckpt_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    best, bad_evals, step, history = float("inf"), 0, 0, []
    state_path = Path(resume_path) if resume_path else None
    if state_path is not None and state_path.exists():
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Cannot resume {state_path} without {checkpoint}")
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        best, bad_evals, step, history = st["best"], st["bad_evals"], st["step"], st["history"]
        print(f"resuming from step {step} (best val_loss {best:.4f})")

    def save_state():
        if state_path is not None:
            tmp = state_path.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "best": best, "bad_evals": bad_evals,
                        "step": step, "history": history}, tmp)
            tmp.replace(state_path)

    t0 = time.time()
    if bad_evals >= cfg.patience:                      # resumed after an early stop
        return {"best_val_loss": best, "history": history, "steps": step}
    while step < cfg.max_steps:
        for batch in train_loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, cfg)
            with autocast(device, cfg.amp):
                loss = _loss(model, _to(batch, device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            step += 1

            if step % cfg.log_every == 0:
                print(f"step {step:6d}  loss {loss.item():.4f}  lr {lr_at(step, cfg):.2e}  "
                      f"{time.time() - t0:.0f}s")
            if step % cfg.eval_every == 0 or step >= cfg.max_steps:
                metrics = evaluate(model, val_loader, device, cfg.eval_batches)
                history.append({"step": step, **metrics})
                print(f"  eval @ {step}: {metrics}")
                if metrics["val_loss"] < best:
                    best, bad_evals = metrics["val_loss"], 0
                    pending = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
                    torch.save({"model": model.state_dict(), "cfg": model.cfg,
                                "step": step, "metrics": metrics}, pending)
                    pending.replace(checkpoint)
                else:
                    bad_evals += 1
                    if bad_evals >= cfg.patience:
                        print(f"early stop at step {step} (best val_loss {best:.4f})")
                        save_state()
                        return {"best_val_loss": best, "history": history, "steps": step}
                save_state()
            if step >= cfg.max_steps:
                break
    return {"best_val_loss": best, "history": history, "steps": step}
