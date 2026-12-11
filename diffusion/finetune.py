"""Fine-tune Huang's DiT-XL for composer conditioning: rows / difffit / lora / full / routed (time-budgeted).

Data: our cached training latents (scale s_cache) rescaled to Huang's scale (x 1.2465 / s_cache).
Named composers -> rows 3-5; OTHER -> Maestro (label 0) as prior preservation (difffit/lora only).
The net stays in eval mode (no internal dropout layers are active in DiTRotary); label dropout to
the null row is applied here explicitly so it is visible and controllable.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import xl
from .common import default_device, load_config, resolve, synchronize
from .dataset import LatentSplit, cache_dir_for, load_cache_manifest
from .diffusion import GaussianDiffusion
from .train import assert_no_hidden_fallback

DEFAULTS = {
    "rows": {"lr_rows": 1e-3, "lr_shared": 0.0, "other_frac": 0.0, "label_drop": 0.0},
    "difffit": {"lr_rows": 1e-3, "lr_shared": 3e-4, "other_frac": 0.25, "label_drop": 0.1},
    "lora": {"lr_rows": 1e-3, "lr_shared": 1e-4, "other_frac": 0.25, "label_drop": 0.1},
    # Colab runs: deliberately large learning rates (full fine-tunes usually use ~1e-5).
    "full": {"lr_rows": 1e-3, "lr_shared": 1e-4, "other_frac": 0.25, "label_drop": 0.1, "warmup": 300},
    "routed": {"lr_rows": 1e-3, "lr_shared": 1e-3, "other_frac": 0.25, "label_drop": 0.1, "rank": 16},
}


def sample_batch(rng: np.random.Generator, by_class: dict[int, np.ndarray], batch: int, other_frac: float) -> np.ndarray:
    n_other = int(round(batch * other_frac))
    named = rng.integers(0, 3, size=batch - n_other)  # class-balanced over Schubert/Beethoven/Chopin
    idx = [rng.choice(by_class[c]) for c in named] + list(rng.choice(by_class[3], size=n_other))
    return np.array(idx)


@torch.no_grad()
def val_delta(net, diffusion, z_val, y_val, device, pairs: int = 4, seed: int = 4321, bs: int = 32) -> dict:
    """Held-out eps-MSE under the composer's own label minus under Maestro, same (t, eps) pairs."""
    g = torch.Generator().manual_seed(seed)
    n = len(z_val)
    t = (torch.arange(pairs).repeat(n, 1) * (1000 // pairs) + torch.randint(0, 1000 // pairs, (n, pairs), generator=g))
    eps = torch.randn(n, pairs, 4, 128, 16, generator=g)
    out = {"own": torch.zeros(n), "maestro": torch.zeros(n)}
    for i in range(0, n, bs):
        sl = slice(i, i + bs)
        z0 = z_val[sl].to(device).repeat_interleave(pairs, 0)
        tt = t[sl].reshape(-1).to(device)
        ee = eps[sl].reshape(-1, 4, 128, 16).to(device)
        zt = diffusion.q_sample(z0, tt, ee)
        for key, lab in (("own", y_val[sl].repeat_interleave(pairs)), ("maestro", torch.zeros(len(tt), dtype=torch.long))):
            e_hat = net(zt, tt, lab.to(device))
            mse = (e_hat - ee).pow(2).mean(dim=(1, 2, 3)).reshape(-1, pairs).mean(1).cpu()
            out[key][sl] = mse
    d = out["own"] - out["maestro"]
    res = {}
    for lab in xl.COMPOSER_LABELS:
        m = y_val == lab
        res[xl.LABEL_NAMES[lab]] = {"n": int(m.sum()), "delta_mean": float(d[m].mean()),
                                    "delta_se": float(d[m].std() / m.sum().sqrt()), "mse_own": float(out["own"][m].mean())}
    return res


def run(method: str, minutes: float, out_dir: str | Path, batch: int = 16, max_steps: int = 10**9, seed: int = 0,
        log_every: int = 25, ckpt_every: int = 400, verbose: bool = False, **overrides) -> dict:
    dev = default_device()
    assert_no_hidden_fallback(dev)
    hp = {**DEFAULTS[method], **overrides}
    out = resolve(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    manifest = load_cache_manifest(cfg)
    cache = cache_dir_for(cfg)
    k = xl.XL_SCALE / manifest["scale"]
    train = LatentSplit(cache, "train")
    y_cache = train.y.numpy()
    by_class = {c: np.where(y_cache == c)[0] for c in range(4)}
    to_label = torch.tensor([xl.CACHE_TO_LABEL[c] for c in range(4)])

    val = LatentSplit(cache, "validation")
    vy = val.y.numpy()
    vrng = np.random.default_rng(99)
    vidx = np.concatenate([vrng.choice(np.where(vy == c)[0], size=min(64, int((vy == c).sum())), replace=False)
                           for c in range(3)])
    z_val = val.z0[vidx] * k
    y_val = to_label[val.y[vidx]]

    net = xl.composer_model()
    groups = xl.prepare(net, method, hp.get("rank", 8))
    net.to(dev)
    amp = dev.type == "cuda"  # bf16 autocast for the training forward pass on CUDA only
    names = xl.trainable_names(net)
    params = dict(net.named_parameters())
    n_train = sum(params[n].numel() for n in names)
    opt = torch.optim.AdamW([{"params": groups["rows"], "lr": hp["lr_rows"]},
                             {"params": groups["shared"], "lr": hp["lr_shared"]}], weight_decay=0.0)
    base_lrs = [g["lr"] for g in opt.param_groups]
    ema = {n: params[n].detach().clone() for n in names}
    ema_list, param_list = list(ema.values()), [params[n] for n in names]
    diffusion = GaussianDiffusion.from_config(cfg, dev)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    info = {"method": method, "batch": batch, "minutes": minutes, "seed": seed, "trainable_params": n_train,
            "latent_rescale": k, **hp}
    (out / "config.json").write_text(json.dumps(info, indent=2))
    log = open(out / "log.jsonl", "a")

    def save(step):  # EMA weights only (what is evaluated); keeps the full fine-tune checkpoint at ~2.7 GB
        blob = {"method": method, "step": step, "ema": {n: v.detach().cpu() for n, v in ema.items()}, "info": info}
        tmp = out / "checkpoint.pt.tmp"
        torch.save(blob, tmp)
        tmp.replace(out / "checkpoint.pt")

    t0, step, run_loss, run_n = time.time(), 0, torch.zeros((), device=dev), 0
    while step < max_steps and time.time() - t0 < minutes * 60:
        idx = sample_batch(rng, by_class, batch, hp["other_frac"])
        z0 = (train.z0[torch.from_numpy(idx)] * k).to(dev)
        y = to_label[train.y[torch.from_numpy(idx)]]
        if hp["label_drop"] > 0:
            y = torch.where(torch.rand(batch) < hp["label_drop"], torch.full_like(y, xl.NULL), y)
        y = y.to(dev)
        t = torch.randint(0, diffusion.T, (batch,), device=dev)
        eps = torch.randn_like(z0)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            pred = net(diffusion.q_sample(z0, t, eps), t, y)
        loss = F.mse_loss(pred.float(), eps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([params[n] for n in names], 1.0)
        warm = min(1.0, (step + 1) / hp.get("warmup", 100))
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * warm
        opt.step()
        decay = min(0.998, (1 + step) / (10 + step))  # EMA warmup: short runs must not stay near init
        with torch.no_grad():
            torch._foreach_lerp_(ema_list, [p.detach() for p in param_list], 1 - decay)
        step += 1
        run_loss += loss.detach()
        run_n += 1
        if step % log_every == 0:
            synchronize(dev)
            el = time.time() - t0
            row = {"step": step, "loss": round(float(run_loss) / run_n, 5), "elapsed_s": round(el, 1),
                   "s_per_step": round(el / step, 3)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if verbose:
                print(row, flush=True)
            run_loss, run_n = torch.zeros((), device=dev), 0
        if step % ckpt_every == 0:
            save(step)
    save(step)
    elapsed = time.time() - t0
    with torch.no_grad():  # evaluate the EMA weights
        for n in names:
            params[n].copy_(ema[n])
    vd = val_delta(net, diffusion, z_val, y_val, dev)
    res = {**info, "steps": step, "train_seconds": round(elapsed, 1), "samples_seen": step * batch,
           "val_delta_own_minus_maestro": vd}
    (out / "result.json").write_text(json.dumps(res, indent=2))
    log.close()
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=xl.METHODS)
    ap.add_argument("--minutes", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=10**9)
    a = ap.parse_args()
    print(json.dumps(run(a.method, a.minutes, a.out, a.batch, a.max_steps), indent=2))
