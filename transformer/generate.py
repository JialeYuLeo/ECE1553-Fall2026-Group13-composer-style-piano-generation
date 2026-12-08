"""Generate fixed-length pieces per composer with classifier-free guidance, as MIDI.

    python -m transformer.generate --ckpt runs/tf_base/best.pt --out generated/tf_base \
        --n-per-composer 20 --bars 16 --guidance 1 2 3

Writes one MIDI per sample plus manifest.csv (the shared output format every model in
the comparison should produce): sample_id, model, composer, label, guidance, seed,
batch_row, bars, n_tokens, midi_path, tokens_path
(seed + batch_row identify a sample; all rows of one batch share the seed).

Guidance: logits = l_null + g * (l_cond - l_null).  g=1 plain conditional sampling,
g>1 pushes harder toward the composer, g=0 unconditional.
Pieces longer than the context are generated with a sliding window: when the window is
full, the cache is rebuilt from the most recent `--keep` tokens (starting on a bar).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import LabelMap
from .layers import KVCache
from .model import load_checkpoint
from .train import autocast, pick_device


def top_p_sample(logits, temperature: float, top_p: float, generator=None):
    if temperature <= 0:
        return logits.argmax(-1)
    probs = F.softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        sp, idx = probs.sort(dim=-1, descending=True)
        sp = sp.masked_fill(sp.cumsum(-1) - sp > top_p, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, idx, sp)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


@torch.no_grad()
def generate(model, style_id: torch.Tensor, *, bar_id: int, n_bars: int,
             guidance: float = 1.0, temperature: float = 1.0, top_p: float = 0.95,
             banned_ids=(), max_tokens: int = 8192, keep: int | None = None,
             generator=None) -> list[list[int]]:
    """Generates `n_bars` bars for each label in style_id (B,). Returns token id lists,
    each starting with Bar and cut just before the (n_bars + 1)-th Bar token."""
    model.eval()
    device = style_id.device
    B, ctx = style_id.size(0), model.cfg.context
    keep = keep or ctx // 2
    use_cfg = guidance != 1.0
    seqs = torch.full((B, 1), bar_id, dtype=torch.long, device=device)
    bars = torch.ones(B, dtype=torch.long, device=device)
    done = torch.zeros(B, dtype=torch.bool, device=device)
    end = torch.full((B,), -1, dtype=torch.long, device=device)

    def fresh(window):
        caches = [KVCache(len(model.blocks)) for _ in range(2 if use_cfg else 1)]
        return caches, window

    def step(caches, feed):
        with autocast(device):
            lc = model(feed, style_id, cache=caches[0])[:, -1].float()
            if not use_cfg:
                return lc
            lu = model(feed, style_id, drop_style=True, cache=caches[1])[:, -1].float()
        return lu + guidance * (lc - lu)

    caches, feed = fresh(seqs)
    while not bool(done.all()) and seqs.size(1) < max_tokens:
        if caches[0].length + feed.size(1) + (1 if caches[0].length == 0 else 0) > ctx:
            # Slide: restart from the last `keep` tokens, beginning on a Bar if possible.
            window = seqs[:, -keep:]
            first_bar = (window == bar_id).float().argmax(1).min().item()
            caches, feed = fresh(window[:, first_bar:])
        logits = step(caches, feed)
        if banned_ids:
            logits[:, list(banned_ids)] = float("-inf")
        nxt = top_p_sample(logits, temperature, top_p, generator)
        is_bar = nxt == bar_id
        bars = bars + is_bar.long()
        finish = (~done) & is_bar & (bars > n_bars)
        end = torch.where(finish, torch.full_like(end, seqs.size(1)), end)
        done = done | finish
        seqs = torch.cat([seqs, nxt[:, None]], dim=1)
        feed = nxt[:, None]
    out = []
    for i in range(B):
        e = int(end[i]) if int(end[i]) >= 0 else seqs.size(1)
        out.append(seqs[i, :e].tolist())
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", help="defaults to the path stored in the checkpoint")
    p.add_argument("--data-root", default=".", help="base for a relative tokenizer path")
    p.add_argument("--model-name", default="transformer")
    p.add_argument("--composers", nargs="*", help="subset of the checkpoint's labels")
    p.add_argument("--n-per-composer", type=int, default=10)
    p.add_argument("--bars", type=int, default=16)
    p.add_argument("--guidance", type=float, nargs="+", default=[1.0])
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    from miditok import REMI
    device = pick_device()
    model, ckpt = load_checkpoint(a.ckpt, map_location=device)
    model.to(device)
    labels = LabelMap.from_dict(ckpt["labels"])
    tok_path = Path(a.tokenizer or ckpt["tokenizer"])
    if not tok_path.is_absolute() and not tok_path.exists():
        tok_path = Path(a.data_root) / tok_path
    tokenizer = REMI(params=tok_path)
    bar_id = tokenizer.vocab["Bar_None"]
    banned = [tokenizer.vocab[t] for t in tokenizer.special_tokens if t in tokenizer.vocab]

    names = a.composers or labels.names
    out = Path(a.out)
    (out / "midi").mkdir(parents=True, exist_ok=True)
    (out / "tokens").mkdir(parents=True, exist_ok=True)
    rows = []
    for g in a.guidance:
        for name in names:
            label = labels.index(name)
            disp = labels.names[label]
            made = 0
            while made < a.n_per_composer:
                n = min(a.batch_size, a.n_per_composer - made)
                seed = a.seed + 1000 * label + made
                gen = torch.Generator(device=device).manual_seed(seed)
                sid = torch.full((n,), label, dtype=torch.long, device=device)
                seqs = generate(model, sid, bar_id=bar_id, n_bars=a.bars, guidance=g,
                                temperature=a.temperature, top_p=a.top_p,
                                banned_ids=banned, max_tokens=a.max_tokens, generator=gen)
                for j, ids in enumerate(seqs):
                    slug = disp.split()[-1].lower()
                    sample_id = f"{a.model_name}_{slug}_g{g:g}_{made + j:03d}"
                    midi_path = out / "midi" / f"{sample_id}.mid"
                    tok_file = out / "tokens" / f"{sample_id}.json"
                    tokenizer.decode(ids).dump_midi(midi_path)
                    tok_file.write_text(json.dumps({"ids": ids}))
                    rows.append({"sample_id": sample_id, "model": a.model_name,
                                 "composer": disp, "label": label, "guidance": g,
                                 "seed": seed, "batch_row": j, "bars": sum(t == bar_id for t in ids),
                                 "n_tokens": len(ids), "midi_path": midi_path.as_posix(),
                                 "tokens_path": tok_file.as_posix()})
                made += n
            print(f"g={g:g} {disp}: {made} samples")
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} samples to {out}")


if __name__ == "__main__":
    main()
