"""Generate fixed-length pieces per composer with classifier-free guidance, as MIDI.

    python -m transformer.generate --ckpt runs/tf_base/best.pt --out generated/tf_base \
        --n-per-composer 20 --bars 16 --guidance 1 2 3

Writes one MIDI per sample plus manifest.csv (the shared output format every model in
the comparison should produce): sample_id, model, composer, label, guidance, seed,
batch_row, bars, n_tokens, midi_path, tokens_path, followed by the prompt/candidate columns
below (empty when those options are off).
(seed + batch_row identify a sample; all rows of one batch share the seed).

Guidance: logits = l_null + g * (l_cond - l_null).  g=1 plain conditional sampling,
g>1 pushes harder toward the composer, g=0 unconditional.
Pieces longer than the context are generated with a sliding window: when the window is
full, the cache is rebuilt from the most recent `--keep` tokens (starting on a bar).

Prompted generation (--prompt-bars N): each sample starts from N bars of a real piece by
the requested composer, taken from --prompt-split (default: validation, which the generator
never trains on and the style evaluator's reference never uses). The model then writes
--bars new bars. midi/ holds only the new bars, so the evaluator scores the generated part
alone; midi_full/ holds prompt + continuation for listening. copy_frac16 is the share of
the continuation's 16-token windows that also occur in the source piece (near 0 = new
material, near 1 = copied).

Candidate selection (--candidates K): K candidates are sampled per sample and the one the
model itself finds most typical of the requested composer is kept: the highest label
log-likelihood ratio, sum over generated tokens of log p(x | composer) - log p(x | null).
Both terms come from the two forward passes CFG already makes, so the style evaluator plays
no part in the choice. --rank-by mean divides by the number of generated tokens instead.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import LabelMap, load_split
from .layers import KVCache
from .model import load_checkpoint
from .runtime import autocast, pick_device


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
             generator=None, prompt: list[int] | None = None, return_scores: bool = False):
    """Generates `n_bars` bars for each label in style_id (B,).

    Without a prompt, each sequence starts with Bar and is cut just before the
    (n_bars + 1)-th Bar token; that list is returned. With `prompt` (token ids starting
    with Bar and ending just before a Bar, shared by every row), generation continues
    after it for n_bars new bars, and the returned lists are the full sequences
    (prompt + continuation). Use `continuation_start` to split them.

    return_scores=True also returns a dict of (B,) arrays: `llr_sum` and `llr_mean`, the
    label log-likelihood ratio log p(x|composer) - log p(x|null) over generated tokens
    (unscaled model distributions, before temperature/top-p), and `n_scored`.
    """
    model.eval()
    device = style_id.device
    B, ctx = style_id.size(0), model.cfg.context
    keep = keep or ctx // 2
    use_null = guidance != 1.0 or return_scores
    if prompt:
        if prompt[0] != bar_id:
            raise ValueError("prompt must start with a Bar token")
        p = torch.tensor(prompt, dtype=torch.long, device=device)
        if p.numel() + 1 > ctx:
            raise ValueError(f"prompt of {p.numel()} tokens does not fit the context ({ctx})")
        seqs = p[None].expand(B, -1).clone()
    else:
        seqs = torch.full((B, 1), bar_id, dtype=torch.long, device=device)
    start = seqs.size(1) if prompt else 0
    bars = (seqs == bar_id).sum(1)
    limit = n_bars + (int(bars[0]) if prompt else 0)
    done = torch.zeros(B, dtype=torch.bool, device=device)
    end = torch.full((B,), -1, dtype=torch.long, device=device)
    llr = torch.zeros(B, dtype=torch.float32, device=device)
    n_scored = torch.zeros(B, dtype=torch.long, device=device)

    def fresh(window):
        caches = [KVCache(len(model.blocks)) for _ in range(2 if use_null else 1)]
        return caches, window

    def step(caches, feed):
        with autocast(device):
            lc = model(feed, style_id, cache=caches[0])[:, -1].float()
            lu = (model(feed, style_id, drop_style=True, cache=caches[1])[:, -1].float()
                  if use_null else None)
        # A new tensor either way: banned tokens are masked in place on the guided logits,
        # which must not touch lc/lu (they are used for the label log-likelihood ratio).
        guided = lc.clone() if guidance == 1.0 else lu + guidance * (lc - lu)
        return guided, lc, lu

    caches, feed = fresh(seqs)
    while not bool(done.all()) and seqs.size(1) < max_tokens:
        if caches[0].length + feed.size(1) + (1 if caches[0].length == 0 else 0) > ctx:
            # Slide: restart from the last `keep` tokens, beginning on a Bar if possible.
            window = seqs[:, -keep:]
            first_bar = (window == bar_id).float().argmax(1).min().item()
            caches, feed = fresh(window[:, first_bar:])
        logits, lc, lu = step(caches, feed)
        if banned_ids:
            logits[:, list(banned_ids)] = float("-inf")
        nxt = top_p_sample(logits, temperature, top_p, generator)
        if return_scores:
            gain = (F.log_softmax(lc, -1).gather(1, nxt[:, None])
                    - F.log_softmax(lu, -1).gather(1, nxt[:, None])).squeeze(1)
            is_last = nxt == bar_id
            counted = ~done & ~(is_last & (bars + 1 > limit))   # the closing Bar isn't kept
            llr += torch.where(counted, gain, torch.zeros_like(gain))
            n_scored += counted.long()
        is_bar = nxt == bar_id
        bars = bars + is_bar.long()
        finish = (~done) & is_bar & (bars > limit)
        end = torch.where(finish, torch.full_like(end, seqs.size(1)), end)
        done = done | finish
        seqs = torch.cat([seqs, nxt[:, None]], dim=1)
        feed = nxt[:, None]
    out = []
    for i in range(B):
        e = int(end[i]) if int(end[i]) >= 0 else seqs.size(1)
        out.append(seqs[i, :e].tolist())
    if not return_scores:
        return out
    n = n_scored.clamp(min=1).float()
    return out, {"llr_sum": llr.cpu().numpy(), "llr_mean": (llr / n).cpu().numpy(),
                 "n_scored": n_scored.cpu().numpy(), "start": start}


def continuation_start(ids: list[int], prompt_len: int, bar_id: int) -> int:
    """Index of the first Bar at or after the end of the prompt. Notes the model adds to the
    prompt's last bar before starting a new one stay with the prompt."""
    for i in range(prompt_len, len(ids)):
        if ids[i] == bar_id:
            return i
    return len(ids)


class PromptBank:
    """Real pieces per label from one split, to take prompts from."""

    def __init__(self, root, split: str, labels: LabelMap, bar_id: int, min_bars: int,
                 processed: str | Path = "data/processed"):
        df = load_split(Path(root), split, labels, processed=processed)
        self.bar_id = bar_id
        self.by_label: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] = {}
        for row in df.itertuples():
            payload = json.loads((Path(root) / row.remi_path).read_text(encoding="utf-8"))
            ids = np.asarray(payload["ids"], dtype=np.int64)
            bars = np.flatnonzero(ids == bar_id)
            if len(bars) > min_bars:                      # need min_bars complete bars + 1
                self.by_label.setdefault(int(row.label), []).append((str(row.sample_id), ids, bars))
        if not self.by_label:
            raise ValueError(f"no usable pieces in the {split} split")

    def sample(self, label: int, n_bars: int, max_tokens: int, rng: np.random.Generator):
        """Returns (source_id, start_bar, prompt ids, source ids). Tries random pieces and
        start bars until the prompt fits in max_tokens."""
        pieces = self.by_label.get(label)
        if not pieces:
            raise ValueError(f"no prompt pieces for label {label}")
        for _ in range(200):
            sid, ids, bars = pieces[rng.integers(len(pieces))]
            b0 = int(rng.integers(len(bars) - n_bars))
            prompt = ids[bars[b0]:bars[b0 + n_bars]]
            if 0 < len(prompt) <= max_tokens:
                return sid, b0, prompt.tolist(), ids
        raise ValueError(f"no {n_bars}-bar prompt under {max_tokens} tokens for label {label}")


def copy_fraction(cont: list[int], source: np.ndarray, n: int = 16) -> float:
    """Share of the continuation's n-token windows that also appear in the source piece."""
    if len(cont) < n or len(source) < n:
        return float("nan")
    src = {tuple(source[i:i + n].tolist()) for i in range(len(source) - n + 1)}
    wins = [tuple(cont[i:i + n]) for i in range(len(cont) - n + 1)]
    return float(np.mean([w in src for w in wins]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", help="defaults to the path stored in the checkpoint")
    p.add_argument("--data-root", default=".", help="base for a relative tokenizer path and the prompt split")
    p.add_argument("--model-name", default="transformer")
    p.add_argument("--composers", nargs="*", help="subset of the checkpoint's labels")
    p.add_argument("--n-per-composer", type=int, default=10)
    p.add_argument("--bars", type=int, default=16, help="new bars per sample")
    p.add_argument("--guidance", type=float, nargs="+", default=[1.0])
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--batch-size", type=int, default=10, help="rows per forward pass (samples x candidates)")
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompt-bars", type=int, default=0, help="start from N real bars (0 = off)")
    p.add_argument("--prompt-split", default="validation", choices=["train", "validation", "test"])
    p.add_argument("--processed-dir", help="preprocessed data for prompts (default: the one the "
                                          "checkpoint was trained on)")
    p.add_argument("--max-prompt-tokens", type=int, default=0, help="0 = half the context")
    p.add_argument("--candidates", type=int, default=1, help="sample K, keep the most composer-typical")
    p.add_argument("--rank-by", choices=["sum", "mean"], default="sum")
    a = p.parse_args(argv)
    if a.candidates < 1:
        p.error("--candidates must be >= 1")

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

    prompted, K = a.prompt_bars > 0, a.candidates
    bank = None
    if prompted:
        # Prompts come from the same preprocessing the model was trained on.
        processed = a.processed_dir or ckpt.get("processed_dir") or "data/processed"
        bank = PromptBank(a.data_root, a.prompt_split, labels, bar_id, a.prompt_bars, processed)
        print(f"prompts from {processed}/{a.prompt_split}")
        max_prompt = a.max_prompt_tokens or model.cfg.context // 2
        print("prompt pieces per label:", {labels.names[k]: len(v) for k, v in bank.by_label.items()})

    names = a.composers or labels.names
    out = Path(a.out)
    for d in ("midi", "tokens") + (("midi_full",) if prompted else ()):
        (out / d).mkdir(parents=True, exist_ok=True)
    rows = []
    for g in a.guidance:
        for name in names:
            label = labels.index(name)
            disp = labels.names[label]
            slug = disp.split()[-1].lower()
            made = 0
            # One prompt per sample, so prompted runs go one sample (x K candidates) at a time.
            per_job = 1 if prompted else max(1, a.batch_size // K)
            while made < a.n_per_composer:
                n = min(per_job, a.n_per_composer - made)
                seed = a.seed + 1000 * label + made
                gen = torch.Generator(device=device).manual_seed(seed)
                if prompted:
                    src_id, b0, prompt, src_ids = bank.sample(label, a.prompt_bars, max_prompt,
                                                              np.random.default_rng(seed))
                else:
                    prompt = None
                sid = torch.full((n * K,), label, dtype=torch.long, device=device)
                # The ratio needs the null pass: free when g != 1 (CFG runs it anyway),
                # required when ranking candidates, skipped otherwise.
                scored = K > 1 or g != 1.0
                res = generate(model, sid, bar_id=bar_id, n_bars=a.bars, guidance=g,
                               temperature=a.temperature, top_p=a.top_p,
                               banned_ids=banned, max_tokens=a.max_tokens, generator=gen,
                               prompt=prompt, return_scores=scored)
                seqs, sc = res if scored else (res, None)
                rank = (sc["llr_sum"] if a.rank_by == "sum" else sc["llr_mean"]) if scored \
                    else np.zeros(n * K)
                for j in range(n):
                    rows_j = list(range(j * K, (j + 1) * K))
                    best = rows_j[int(np.argmax(rank[rows_j]))]
                    full = seqs[best]
                    cut = continuation_start(full, len(prompt), bar_id) if prompted else 0
                    ids = full[cut:]
                    sample_id = f"{a.model_name}_{slug}_g{g:g}_{made + j:03d}"
                    midi_path = out / "midi" / f"{sample_id}.mid"
                    tok_file = out / "tokens" / f"{sample_id}.json"
                    tokenizer.decode(ids).dump_midi(midi_path)
                    payload = {"ids": ids}
                    row = {"sample_id": sample_id, "model": a.model_name,
                           "composer": disp, "label": label, "guidance": g,
                           "seed": seed, "batch_row": best, "bars": sum(t == bar_id for t in ids),
                           "n_tokens": len(ids), "midi_path": midi_path.as_posix(),
                           "tokens_path": tok_file.as_posix(),
                           "candidates": K, "rank_by": a.rank_by,
                           "label_llr_sum": round(float(sc["llr_sum"][best]), 4) if scored else "",
                           "label_llr_mean": round(float(sc["llr_mean"][best]), 5) if scored else "",
                           "label_llr_sum_median_candidates":
                               round(float(np.median(sc["llr_sum"][rows_j])), 4) if scored else "",
                           "prompt_split": "", "prompt_source": "", "prompt_start_bar": "",
                           "prompt_bars": 0, "copy_frac16": "", "midi_full_path": ""}
                    if prompted:
                        full_path = out / "midi_full" / f"{sample_id}.mid"
                        tokenizer.decode(full).dump_midi(full_path)
                        payload.update({"full_ids": full, "prompt_len": len(prompt),
                                        "continuation_start": cut, "prompt_source": src_id,
                                        "prompt_start_bar": b0})
                        row.update({"prompt_split": a.prompt_split, "prompt_source": src_id,
                                    "prompt_start_bar": b0, "prompt_bars": a.prompt_bars,
                                    "copy_frac16": round(copy_fraction(ids, src_ids), 4),
                                    "midi_full_path": full_path.as_posix()})
                    tok_file.write_text(json.dumps(payload))
                    rows.append(row)
                made += n
            print(f"g={g:g} {disp}: {made} samples")
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} samples to {out}")
    if prompted:
        cf = [r["copy_frac16"] for r in rows if r["copy_frac16"] == r["copy_frac16"]]
        if cf:
            print(f"copy_frac16: median {np.median(cf):.3f}, max {np.max(cf):.3f} "
                  "(share of new 16-token windows found in the prompt's source piece)")


if __name__ == "__main__":
    main()
