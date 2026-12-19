"""Train the composer transformer.

    python -m transformer.train --data-root . --out runs/tf_base --preset base
    python -m transformer.train --data-root . --out runs/tf_base_expressive --preset base \
        --processed-dir data/processed_expressive      # data from transformer/preprocess.py

Everything needed to resume lives in --out: rerunning the same command after a Colab
disconnect continues from the last evaluation. Outputs:
    best.pt        best-validation weights + config + label map (used by generate.py)
    state.pt       full training state for resuming
    history.json   eval metrics over time
    run.json       the arguments and data statistics of this run
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .data import (DEFAULT_COMPOSERS, DEFAULT_HOLDOUT, ChunkSampler, load_split,
                   make_label_map)
from .model import PRESETS, ComposerTransformer, TransformerConfig, count_params


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device, enabled=True):
    """bf16 where supported (A100/L4), else fp16 (T4). No-op off CUDA."""
    if device.type != "cuda" or not enabled:
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def lr_at(step, a) -> float:
    if step < a.warmup_steps:
        return a.lr * (step + 1) / a.warmup_steps
    t = min(1.0, (step - a.warmup_steps) / max(1, a.max_steps - a.warmup_steps))
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def make_optimizer(model, a):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (decay if p.dim() >= 2 and "emb" not in n else no_decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=a.lr, betas=(0.9, 0.95))


@torch.no_grad()
def evaluate(model, batches, device, n_styles: int) -> dict:
    """Mean val loss, plus per-composer loss and the conditional-vs-null gap
    (how much the composer label helps; > 0 means the label is being used)."""
    model.eval()
    tot, tot_null, per = 0.0, 0.0, {}
    for b in batches:
        tok, sid = b["tokens"].to(device), b["style_id"].to(device)
        with autocast(device):
            l = model.loss(tok, sid, reduction="none").view(tok.size(0), -1)
            logits_null = model(tok[:, :-1], sid, drop_style=True)
        mask = (tok != model.cfg.pad_id).float()
        per_seq = (l * mask).sum(1) / mask.sum(1).clamp(min=1)
        ln = torch.nn.functional.cross_entropy(
            logits_null.reshape(-1, logits_null.size(-1)).float(), tok.reshape(-1),
            ignore_index=model.cfg.pad_id, reduction="none").view(tok.size(0), -1)
        tot += per_seq.mean().item()
        tot_null += ((ln * mask).sum(1) / mask.sum(1).clamp(min=1)).mean().item()
        for s, v in zip(sid.tolist(), per_seq.tolist()):
            per.setdefault(s, []).append(v)
    model.train()
    n = max(1, len(batches))
    return {"val_loss": tot / n, "val_loss_null": tot_null / n,
            "label_gain": (tot_null - tot) / n,
            "val_loss_by_label": {k: float(np.mean(v)) for k, v in sorted(per.items())}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-root", default=".", help="repo root containing data/processed")
    p.add_argument("--processed-dir", default="data/processed",
                   help="preprocessed data, relative to --data-root: the shared data/processed or a "
                        "transformer/preprocess.py variant (e.g. data/processed_expressive)")
    p.add_argument("--out", required=True, help="run directory (put it on Drive in Colab)")
    p.add_argument("--preset", choices=list(PRESETS), default="base")
    p.add_argument("--d-model", type=int); p.add_argument("--n-layers", type=int)
    p.add_argument("--n-heads", type=int)
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--adapter-every", type=int, default=2, help="0 = no adapters (v3 model B)")
    p.add_argument("--cfg-drop", type=float, default=0.12)
    p.add_argument("--composers", nargs="+", default=DEFAULT_COMPOSERS)
    p.add_argument("--holdout", nargs="*", default=DEFAULT_HOLDOUT)
    p.add_argument("--no-other", action="store_true", help="drop pieces by other composers")
    p.add_argument("--no-balance", action="store_true", help="sample pieces by length only")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--max-steps", type=int, default=30_000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-batches", type=int, default=40)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-pieces", type=int, default=0, help="debug: cap pieces per split")
    a = p.parse_args(argv)

    torch.manual_seed(a.seed)
    root, out = Path(a.data_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()

    from miditok import REMI
    tok_path = root / a.processed_dir / "remi" / "tokenizer.json"
    tokenizer = REMI(params=tok_path)
    bar_id = tokenizer.vocab.get("Bar_None")

    labels = make_label_map(a.composers, use_other=not a.no_other)
    train_df = load_split(root, "train", labels, a.holdout, a.processed_dir)
    val_df = load_split(root, "validation", labels, a.holdout, a.processed_dir)
    if a.max_pieces:
        train_df, val_df = train_df.head(a.max_pieces), val_df.head(a.max_pieces)
    train_s = ChunkSampler(root, train_df, a.context, bar_id, tokenizer.pad_token_id,
                           balance=not a.no_balance, seed=a.seed)
    val_s = ChunkSampler(root, val_df, a.context, bar_id, tokenizer.pad_token_id,
                         balance=True, seed=a.seed + 1)
    val_batches = val_s.fixed_batches(a.batch_size, a.eval_batches)

    arch = dict(PRESETS[a.preset])
    for k in ("d_model", "n_layers", "n_heads"):
        if getattr(a, k) is not None:
            arch[k] = getattr(a, k)
    cfg = TransformerConfig(vocab_size=len(tokenizer), pad_id=tokenizer.pad_token_id,
                            context=a.context, dropout=a.dropout, n_styles=labels.n_styles,
                            cfg_drop_prob=a.cfg_drop, adapter_every=a.adapter_every, **arch)
    model = ComposerTransformer(cfg).to(device)

    info = {"args": vars(a), "config": cfg.to_dict(), "labels": labels.to_dict(),
            "params": count_params(model), "device": str(device),
            "train_pieces": len(train_s), "train_tokens": train_s.total_tokens(),
            "train_pieces_by_label": train_s.label_counts(),
            "val_pieces": len(val_s), "val_pieces_by_label": val_s.label_counts()}
    (out / "run.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps({k: v for k, v in info.items() if k != "args"}, indent=2, default=str))

    opt = make_optimizer(model, a)
    use_scaler = device.type == "cuda" and not a.no_amp and not torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    best, bad, step, history = float("inf"), 0, 0, []
    state_path, best_path = out / "state.pt", out / "best.pt"
    if state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        best, bad, step, history = st["best"], st["bad"], st["step"], st["history"]
        train_s.rng = np.random.default_rng(a.seed + step)
        print(f"Resuming from step {step} (best val_loss {best:.4f})")

    def atomic_save(obj, path: Path):
        tmp = path.with_suffix(".tmp")
        torch.save(obj, tmp)
        tmp.replace(path)

    meta = {"config": cfg.to_dict(), "labels": labels.to_dict(),
            "tokenizer": str(tok_path.as_posix()), "processed_dir": Path(a.processed_dir).as_posix()}
    if bad >= a.patience:
        print("Run already early-stopped; nothing to do.")
        return
    batches = train_s.batches(a.batch_size)
    model.train()
    t0 = time.time()
    while step < a.max_steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)
        opt.zero_grad(set_to_none=True)
        for _ in range(a.grad_accum):
            b = next(batches)
            with autocast(device, not a.no_amp):
                loss = model.loss(b["tokens"].to(device), b["style_id"].to(device)) / a.grad_accum
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1

        if step % a.log_every == 0:
            el = time.time() - t0
            print(f"step {step:6d}  loss {loss.item() * a.grad_accum:.4f}  "
                  f"lr {lr_at(step, a):.2e}  {el:.0f}s", flush=True)
        if step % a.eval_every == 0 or step >= a.max_steps:
            m = evaluate(model, val_batches, device, labels.n_styles)
            history.append({"step": step, "time": time.time() - t0, **m})
            print(f"  eval @ {step}: val_loss {m['val_loss']:.4f}  null {m['val_loss_null']:.4f}"
                  f"  label_gain {m['label_gain']:+.4f}", flush=True)
            if m["val_loss"] < best:
                best, bad = m["val_loss"], 0
                atomic_save({"model": model.state_dict(), "step": step, "metrics": m, **meta},
                            best_path)
            else:
                bad += 1
            (out / "history.json").write_text(json.dumps(history, indent=2))
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(),
                         "scaler": scaler.state_dict(), "best": best, "bad": bad,
                         "step": step, "history": history}, state_path)
            if bad >= a.patience:
                print(f"Early stop at step {step} (best val_loss {best:.4f})")
                break
    print(f"Done. Best val_loss {best:.4f}; checkpoint {best_path}")


if __name__ == "__main__":
    main()
