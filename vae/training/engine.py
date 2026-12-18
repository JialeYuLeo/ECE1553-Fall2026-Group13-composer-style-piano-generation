"""Train one stage, resume from the latest step and select by validation CE."""

import json
import math
import time

import numpy as np
import torch

from vae.checkpoints import read_best, restore
from vae.data.sampling import FamilySampler, WindowSampler
from vae.models import codec
from vae.models.pedal import pedal_losses
from vae.models.priors import objective
from vae.models.style import losses, monitor
from vae.runtime import DEVICE, amp, save
from vae.training.validation import metric, symbols


def batch_losses(stage, model, train_data, indices, cfg):
    """Return summed token CE and the stage-specific auxiliary loss."""
    if stage == "codec":
        x, y = codec.pack(train_data.clips(indices), train_data.labels[indices], cfg)
        ce, cost, _ = model(x, y)
        return ce, cfg["commitment"] * cost * len(indices)
    batch = train_data.batch(indices)
    if stage == "accompaniment":
        logits, target = model(*batch)
        return objective(logits, target), logits.new_zeros(())
    tokens, _, y = batch
    ce, style = losses(model, tokens, y)
    return ce, cfg["style_weight"] * style


def pedal_step(model, train_data, ids, optimizer, cfg):
    """Train only the independent pedal GRU and its two heads."""
    optimizer.zero_grad(set_to_none=True)
    totals = torch.zeros(2, device=DEVICE)
    for start in range(0, len(ids), cfg["batch"]):
        ix = ids[start : start + cfg["batch"]]
        batch = train_data.batch(ix)
        down = torch.as_tensor(train_data.pedal[ix], device=DEVICE)
        with amp(cfg):
            bce, ce = pedal_losses(*model(*batch), down, model.action_weights)
            terms = torch.stack([bce.sum(), ce.sum()]) / len(ids)
            loss = cfg["pedal_weight"] * terms[0] + cfg["pedal_action_weight"] * terms[1]
        loss.backward()
        totals += terms.detach()
    total = cfg["pedal_weight"] * totals[0] + cfg["pedal_action_weight"] * totals[1]
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite pedal loss")
    optimizer.step()
    return total, dict(pedal_bce=totals[0], pedal_action_ce=totals[1])


def train_step(stage, model, train_data, ids, optimizer, cfg, step):
    size, batch = len(ids), cfg["batch"]
    optimizer.zero_grad(set_to_none=True)
    # Normalize over the entire optimizer step, including accumulated batches.
    token_count = (
        symbols(train_data.lengths[ids])
        if stage == "codec"
        else int(train_data.counts[stage][ids].sum())
    )
    if stage == "melody":
        tokens = train_data.tokens[ids]
        window_count = max(
            1, int(np.any((tokens > 0) & (tokens < len(train_data.vocab)), axis=1).sum())
        )
    else:
        window_count = size
    token_sum = torch.zeros((), device=DEVICE)
    aux_sum = torch.zeros_like(token_sum)
    for j in range(0, size, batch):
        indices = ids[j : j + batch]
        with amp(cfg):
            ce, extra = batch_losses(stage, model, train_data, indices, cfg)
            loss = ce / token_count + extra / window_count
        loss.backward()
        token_sum += ce.detach() / token_count
        aux_sum += extra.detach() / window_count
    total = token_sum + aux_sum
    if not torch.isfinite(total):
        raise FloatingPointError(f"Non-finite loss at {step}")
    optimizer.step()
    return total, dict(token_ce=token_sum, weighted_extra=aux_sum)


# Token models select by code CE. The standalone pedal model selects by its own loss.
def fit(folder, model, train_data, validation_data, stage, cfg):
    batch, limit = cfg["batch"], cfg["max_steps"][stage]
    size = batch * cfg["accum"]
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    start_step, best, stale, best_step = 0, math.inf, 0, 0
    if (folder / "last.pt").exists():
        checkpoint = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        start_step, best, best_step, stale = (
            checkpoint[k] for k in ("step", "best", "best_step", "stale")
        )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng"])
        if DEVICE.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        print("Resume", start_step, "best", best_step, "stale", stale, flush=True)
    if start_step >= limit or stale >= cfg["patience"]:
        return
    sampler = (
        FamilySampler(train_data, train_data.families, cfg["seed"])
        if stage == "codec"
        else WindowSampler(train_data, cfg["seed"])
    )
    start = time.monotonic()
    for step in range(start_step + 1, limit + 1):
        model.train()
        ids = sampler.draw(step, size)
        if stage == "pedal":
            total, details = pedal_step(model, train_data, ids, optimizer, cfg)
        else:
            total, details = train_step(stage, model, train_data, ids, optimizer, cfg, step)
            if stage == "melody":
                details["style_ce"] = details["weighted_extra"] / cfg["style_weight"]
        validate_now = step in (1, limit) or step % cfg["validate_every"] == 0
        if validate_now or step % 25 == 0:
            dt = (time.monotonic() - start) / (step - start_step)
            parts = "  ".join(f"{key} {float(v):.5f}" for key, v in details.items())
            print(
                f"{stage} {step}/{limit} {parts} total {float(total):.5f}  {dt:.3f} s/step  stage ETA {(limit - step) * dt / 60:.1f} min",
                flush=True,
            )
        if not validate_now:
            continue
        value, stats = metric(stage, model.eval(), validation_data, cfg)
        if stage == "melody":
            stats.update(monitor(model, validation_data, cfg))
        if value < best:
            best, best_step, stale = value, step, 0
        else:
            stale += 1
        row = dict(
            step=step,
            train_loss=float(total),
            validation=stats,
            best=best,
            best_step=best_step,
            stale=stale,
        )
        row.update({name: float(value) for name, value in details.items()})
        checkpoint = dict(**row, model=model.state_dict())
        if best_step == step:
            save(folder / "best.pt", checkpoint)
        save(
            folder / "last.pt",
            dict(
                **checkpoint,
                optimizer=optimizer.state_dict(),
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if DEVICE.type == "cuda" else None,
            ),
        )
        with (folder / "metrics.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(
            f"Best step {best_step}  validation {best:.5f}  patience {stale}/{cfg['patience']}",
            flush=True,
        )
        if stale >= cfg["patience"]:
            return


def run_stage(run, stage, model, train_data, validation_data, cfg, generate_only):
    folder = run / stage
    model = model.to(DEVICE)
    print(stage, "parameters", sum(p.numel() for p in model.parameters()), flush=True)
    if not generate_only:
        folder.mkdir(exist_ok=True)
        fit(folder, model, train_data, validation_data, stage, cfg)
    checkpoint = read_best(run, stage)
    metric_name = "loss" if stage == "pedal" else "ce"
    print(
        "Selected",
        stage,
        checkpoint["step"],
        "validation",
        metric_name,
        checkpoint["best"],
        flush=True,
    )
    best = dict(step=checkpoint["step"], validation=checkpoint["validation"])
    best[metric_name] = checkpoint["best"]
    return restore(model, checkpoint), best
