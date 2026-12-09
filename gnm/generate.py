"""Sample from a GnM model (released or ours) as in the released inference script.

    python -m gnm.generate --weights mastery.pt --vocab dictionary.pkl --out samples/ \
        --composers bach beethoven chopin mozart --n 20

Released behaviour (default): the prompt is just [Composer_X]; the model samples the
tempo token, then BOS is inserted; nucleus sampling with temperature 1.1 (use 1.0 for the
generality model, as the paper does) and top-p 0.99; a Beat token earlier than the
current beat in the bar is rejected and re-drawn (equivalent to masking it); PAD is never
emitted; stop at EOS, after 1,200 events, or at the 128th Bar (that Bar is dropped).
`--bars N` instead stops after exactly N complete bars (for fixed-length comparisons).
Samples are generated in batches with a KV cache; the distribution is the same as the
released one-at-a-time loop.

Writes midi/*.mid, events/*.txt and manifest.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from .midi import write_midi
from .model import load_weights
from .train import autocast, device_and_amp
from .vocab import Vocab


def top_p_sample(logits, temperature, top_p, generator=None):
    probs = F.softmax(logits / temperature, dim=-1)
    sp, idx = probs.sort(dim=-1, descending=True)
    sp = sp.masked_fill(sp.cumsum(-1) - sp > top_p, 0.0)
    probs = torch.zeros_like(probs).scatter(-1, idx, sp)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


@torch.no_grad()
def generate(model, vocab: Vocab, composer_id: int, n: int, *, temperature=1.1, top_p=0.99,
             max_events=1200, max_bars=128, bars=None, generator=None, device="cpu",
             dtype=None):
    """Returns n token-id lists (prompt included). `bars`: stop after exactly that many
    complete bars (overrides max_bars; max_events still applies)."""
    model.eval()
    V = vocab.size
    beat_ids = torch.tensor(sorted(vocab.beat_pos), device=device)
    beat_vals = torch.tensor([vocab.beat_pos[i] for i in sorted(vocab.beat_pos)], device=device)
    target = (bars + 1) if bars else max_bars

    seqs = torch.full((n, 1), composer_id, dtype=torch.long, device=device)
    cur_pos = torch.zeros(n, dtype=torch.long, device=device)
    n_bars = torch.zeros(n, dtype=torch.long, device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    stop_at = torch.full((n,), -1, dtype=torch.long, device=device)
    cache = model.new_cache()
    feed = seqs
    while not bool(done.all()):
        if cache["len"] + feed.size(1) > model.cfg.max_len:
            break
        with autocast(torch.device(device) if isinstance(device, str) else device, dtype):
            logits = model(feed, cache=cache)[:, -1].float()
        logits[:, vocab.pad_id] = float("-inf")
        # Released rejection rule: no Beat earlier than the current beat in this bar.
        bad = beat_vals[None, :] < cur_pos[:, None]
        logits[:, beat_ids] = logits[:, beat_ids].masked_fill(bad, float("-inf"))
        nxt = top_p_sample(logits, temperature, top_p, generator)
        nxt = torch.where(done, torch.full_like(nxt, vocab.pad_id), nxt)

        is_beat = torch.isin(nxt, beat_ids)
        if bool(is_beat.any()):
            pos = torch.zeros_like(cur_pos)
            pos[is_beat] = beat_vals[torch.searchsorted(beat_ids, nxt[is_beat])]
            cur_pos = torch.where(is_beat, pos, cur_pos)
        is_bar = nxt == vocab.bar_id
        cur_pos = torch.where(is_bar, torch.zeros_like(cur_pos), cur_pos)
        n_bars = n_bars + is_bar.long()

        seqs = torch.cat([seqs, nxt[:, None]], dim=1)
        feed = nxt[:, None]
        if seqs.size(1) == 2:                      # composer, tempo -> insert BOS
            bos = torch.full((n, 1), vocab.bos_id, dtype=torch.long, device=device)
            seqs = torch.cat([seqs, bos], dim=1)
            feed = torch.cat([feed, bos], dim=1)

        L = seqs.size(1)
        hit_bars = (~done) & (n_bars >= target)
        hit_eos = (~done) & (nxt == vocab.eos_id)
        hit_len = (~done) & torch.tensor(L > max_events, device=device).expand(n)
        # Released loop returns generated[:-1]: drop the final token (Bar / EOS / overflow).
        newly = hit_bars | hit_eos | hit_len
        stop_at = torch.where(newly, torch.full_like(stop_at, L - 1), stop_at)
        done = done | newly
    out = []
    for i in range(n):
        e = int(stop_at[i]) if int(stop_at[i]) >= 0 else seqs.size(1)
        out.append([t for t in seqs[i, :e].tolist() if t != vocab.pad_id])
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--weights", required=True, help="released .pt or our best.pt")
    p.add_argument("--vocab", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model-name", default="gnm")
    p.add_argument("--composers", nargs="+", default=["bach", "beethoven", "chopin", "mozart"],
                   help="use 'none' for the generality model")
    p.add_argument("--n", type=int, default=20, help="samples per composer")
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--temperature", type=float, default=1.1)
    p.add_argument("--top-p", type=float, default=0.99)
    p.add_argument("--max-events", type=int, default=1200)
    p.add_argument("--max-bars", type=int, default=128)
    p.add_argument("--bars", type=int, help="exactly N complete bars per sample")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    device, dtype = device_and_amp()
    vocab = Vocab(a.vocab)
    model, _ = load_weights(a.weights, vocab, map_location=device)
    model.to(device)
    out = Path(a.out)
    (out / "midi").mkdir(parents=True, exist_ok=True)
    (out / "events").mkdir(parents=True, exist_ok=True)
    rows = []
    for c_i, comp in enumerate(a.composers):
        cid = vocab.composer_id(comp)
        made = 0
        while made < a.n:
            k = min(a.batch_size, a.n - made)
            seed = a.seed + 10_000 * c_i + made
            gen = torch.Generator(device=device).manual_seed(seed)
            seqs = generate(model, vocab, cid, k, temperature=a.temperature, top_p=a.top_p,
                            max_events=a.max_events, max_bars=a.max_bars, bars=a.bars,
                            generator=gen, device=device, dtype=dtype)
            for j, ids in enumerate(seqs):
                toks = vocab.decode(ids)
                sid = f"{a.model_name}_{comp.lower()}_{made + j:03d}"
                (out / "events" / f"{sid}.txt").write_text("\n".join(toks))
                write_midi(toks, out / "midi" / f"{sid}.mid")
                rows.append({"sample_id": sid, "model": a.model_name, "composer": comp.capitalize(),
                             "seed": seed, "batch_row": j,
                             "bars": sum(t == "Bar_None" for t in toks),
                             "n_tokens": len(toks),
                             "midi_path": (out / "midi" / f"{sid}.mid").as_posix()})
            made += k
        print(f"{comp}: {made} samples")
    with (out / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} samples to {out}")


if __name__ == "__main__":
    main()
