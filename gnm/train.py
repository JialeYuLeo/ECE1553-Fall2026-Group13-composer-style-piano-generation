"""Train GnM: generality pre-training, mastery fine-tuning, or the from-scratch ablation.

    python -m gnm.train --stage finetune --data <events dir> --vocab dictionary.pkl \
        --init <generality weights .pt> --out <run dir>

Defaults per stage come from the released configs and training scripts:

  stage     categories                       adapters        lr (peak->min)  warmup  batch x accum  clip (main/adapter)  epochs
  pretrain  every folder found (pop/folk/cl.) none            1e-4 -> 1e-5    1000    4 x 2          0.5                  200 (released best: 120)
  finetune  bach beethoven chopin mozart     1,3,5,7,9 (new) 1e-5 -> 1e-6    500     4 x 1          0.5 / 2.5            35  (released best: 22)
  scratch   bach beethoven chopin mozart     none            1e-4 -> 1e-5    500     4 x 1          0.5                  50  (released best: 42)

One epoch = n_categories * 1000 segments. The learning rate warms up linearly, then
follows cosine annealing over 500k iterations (so it barely decays in practice), as in
the released code. Adam, no weight decay, BF16 autocast (FP16 + loss scaling on GPUs
without BF16, e.g. a T4). Rerunning the same command resumes from <out>/state.pt.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import torch

from .data import SegmentDataset
from .model import (RELEASED_ADAPTERS, GnMConfig, GnMTransformer, count_params,
                    load_weights)
from .vocab import COMPOSERS, Vocab

STAGES = {
    "pretrain": dict(categories=None, adapters=[], lr=1e-4, min_lr=1e-5, warmup=1000,
                     batch_size=4, accum=2, clip_adapter=0.5, epochs=200, ckpt_interval=5),
    "finetune": dict(categories=[c.lower() for c in COMPOSERS], adapters=RELEASED_ADAPTERS,
                     lr=1e-5, min_lr=1e-6, warmup=500, batch_size=4, accum=1,
                     clip_adapter=2.5, epochs=35, ckpt_interval=1),
    "scratch": dict(categories=[c.lower() for c in COMPOSERS], adapters=[], lr=1e-4,
                    min_lr=1e-5, warmup=500, batch_size=4, accum=1, clip_adapter=0.5,
                    epochs=50, ckpt_interval=2),
}


def device_and_amp():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        # Real BF16 needs compute capability 8.0+ (A100, L4, ...). On a T4 (7.5)
        # torch.cuda.is_bf16_supported() can still return True via emulation, which pushes
        # attention onto PyTorch's slow fallback kernel that stores the full T x T attention
        # matrix in FP32 for every layer (~700 MB per layer at batch 4 x 2400 tokens) and
        # runs out of memory. FP16 (+ loss scaling) uses the memory-efficient kernel there.
        major, _ = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if major >= 8 else torch.float16
        return dev, dtype
    if torch.backends.mps.is_available():
        return torch.device("mps"), None
    return torch.device("cpu"), None


def autocast(device, dtype):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device.type, dtype=dtype)


def lr_at(it, a):
    """Released schedule, per iteration: linear warm-up over warmup*accum iterations,
    then CosineAnnealingLR(T_max=lr_decay_steps, eta_min=min_lr) stepped each iteration."""
    if it // a.accum < a.warmup:
        return a.lr * it / (a.warmup * a.accum)
    k = it - a.warmup * a.accum
    return a.min_lr + (a.lr - a.min_lr) * (1 + math.cos(math.pi * min(k, a.lr_decay_steps)
                                                         / a.lr_decay_steps)) / 2


@torch.no_grad()
def evaluate(model, dset, batch_size, device, dtype):
    model.eval()
    tot, n, correct, count = 0.0, 0, 0, 0
    for b in dset.eval_batches(batch_size):
        inp, tgt = b["inp"].to(device), b["tgt"].to(device)
        with autocast(device, dtype):
            logits = model(inp)
        loss = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1),
            ignore_index=model.cfg.pad_id, reduction="sum")
        mask = tgt != model.cfg.pad_id
        tot += loss.item()
        n += mask.sum().item()
        correct += ((logits.argmax(-1) == tgt) & mask).sum().item()
    model.train()
    return {"val_loss": tot / max(1, n), "val_acc": correct / max(1, n)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--stage", choices=list(STAGES), required=True)
    p.add_argument("--data", required=True, help="folder containing category folders of .pkl events")
    p.add_argument("--vocab", required=True, help="released dictionary.pkl")
    p.add_argument("--out", required=True)
    p.add_argument("--init", help="weights to start from (finetune: the generality model)")
    p.add_argument("--categories", nargs="+")
    p.add_argument("--epochs", type=int)
    p.add_argument("--epoch-steps", type=int, default=1000, help="segments per category per epoch")
    p.add_argument("--batch-size", type=int); p.add_argument("--accum", type=int)
    p.add_argument("--lr", type=float); p.add_argument("--min-lr", type=float)
    p.add_argument("--warmup", type=int)
    p.add_argument("--lr-decay-steps", type=int, default=500_000)
    p.add_argument("--clip", type=float, default=0.5)
    p.add_argument("--clip-adapter", type=float)
    p.add_argument("--seq-len", type=int, default=2400)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--ckpt-interval", type=int)
    p.add_argument("--save-every", type=int, default=500, help="iterations between resume saves")
    p.add_argument("--max-files", type=int, default=0, help="debug: cap files per category")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    for k, v in STAGES[a.stage].items():
        if k == "adapters":
            continue
        if getattr(a, k, None) is None:
            setattr(a, k, v)
    adapters = STAGES[a.stage]["adapters"]

    torch.manual_seed(a.seed)
    out = Path(a.out)
    (out / "epochs").mkdir(parents=True, exist_ok=True)
    device, dtype = device_and_amp()
    vocab = Vocab(a.vocab)

    train_set = SegmentDataset(a.data, vocab, a.seq_len, "train", a.categories,
                               augment=not a.no_augment, max_files_per_category=a.max_files)
    val_set = SegmentDataset(a.data, vocab, a.seq_len, "valid", a.categories,
                             from_start_only=True, max_files_per_category=a.max_files)

    if a.init:
        model, _ = load_weights(a.init, vocab, adapter_positions=adapters, strict=False)
    else:
        model = GnMTransformer(GnMConfig(vocab_size=vocab.size, pad_id=vocab.pad_id,
                                         max_len=a.seq_len, adapter_positions=adapters))
    model.to(device).train()
    iters_per_epoch = len(train_set.categories) * a.epoch_steps // a.batch_size
    info = {"args": vars(a), "config": model.cfg.to_dict(), "params": count_params(model),
            "device": str(device), "amp": str(dtype), "train_files": train_set.counts(),
            "val_files": val_set.counts(), "iters_per_epoch": iters_per_epoch}
    (out / "run.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps({k: v for k, v in info.items() if k != "args"}, indent=2, default=str))

    opt = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=a.lr,
                           betas=(0.9, 0.999), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    adapter_params = [q for n, q in model.named_parameters() if "adapters" in n]
    other_params = [q for n, q in model.named_parameters() if "adapters" not in n]

    it, epoch, history, best = 0, 0, [], float("inf")
    state_path = out / "state.pt"
    if state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        it, epoch, history, best = st["it"], st["epoch"], st["history"], st["best"]
        print(f"Resuming at epoch {epoch}, iteration {it}")

    meta = {"config": model.cfg.to_dict(), "stage": a.stage, "vocab": str(a.vocab)}

    def save(path, extra=None):
        tmp = Path(str(path) + ".tmp")
        torch.save({"model": model.state_dict(), **meta, **(extra or {})}, tmp)
        tmp.replace(path)

    def save_state():
        tmp = state_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "it": it, "epoch": epoch,
                    "history": history, "best": best}, tmp)
        tmp.replace(state_path)

    batches = train_set.train_batches(a.batch_size, seed=a.seed + it)
    t0, it0 = time.time(), it
    total_its = a.epochs * iters_per_epoch
    run_loss, run_n = 0.0, 0
    while epoch < a.epochs:
        while it < (epoch + 1) * iters_per_epoch:
            for g in opt.param_groups:
                g["lr"] = lr_at(it, a)
            b = next(batches)
            with autocast(device, dtype):
                loss = model.loss(b["inp"].to(device), b["tgt"].to(device)) / a.accum
            scaler.scale(loss).backward()
            it += 1
            run_loss += loss.item() * a.accum
            run_n += 1
            if it % a.accum == 0:
                scaler.unscale_(opt)
                finite = all(torch.isfinite(q.grad).all() for q in model.parameters()
                             if q.grad is not None)
                if finite:
                    if adapter_params:
                        torch.nn.utils.clip_grad_norm_(adapter_params, a.clip_adapter)
                    torch.nn.utils.clip_grad_norm_(other_params, a.clip)
                    scaler.step(opt)
                else:
                    print("non-finite gradients; skipping this update")
                scaler.update()
                opt.zero_grad(set_to_none=True)
            if it % 100 == 0:
                spi = (time.time() - t0) / (it - it0)
                eta_h = spi * (total_its - it) / 3600
                print(f"ep {epoch + 1}/{a.epochs} it {it}/{total_its} loss {run_loss / run_n:.4f} "
                      f"lr {lr_at(it, a):.2e} | {spi:.2f} s/it, ~{eta_h:.1f} h left", flush=True)
            if it % a.save_every == 0:
                save_state()
        epoch += 1
        m = evaluate(model, val_set, a.batch_size * 2, device, dtype)
        rec = {"epoch": epoch, "it": it, "train_loss": run_loss / max(1, run_n),
               "time": time.time() - t0, **m}
        history.append(rec)
        run_loss, run_n = 0.0, 0
        print(f"== epoch {epoch}: train {rec['train_loss']:.4f}  val {m['val_loss']:.4f}  "
              f"val_acc {m['val_acc']:.3f}", flush=True)
        if m["val_loss"] < best:
            best = m["val_loss"]
            save(out / "best.pt", {"epoch": epoch, "metrics": m})
        if epoch % a.ckpt_interval == 0:
            save(out / "epochs" / f"ep{epoch:03d}.pt", {"epoch": epoch, "metrics": m})
        (out / "history.json").write_text(json.dumps(history, indent=2))
        save_state()
    print(f"Done: {epoch} epochs, best val_loss {best:.4f}")


if __name__ == "__main__":
    main()
