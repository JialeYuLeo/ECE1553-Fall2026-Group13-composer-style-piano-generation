"""Shared MAESTRO preparation, style classifiers, reference banks and evaluation for v3."""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import data as D
from .models import Judge, StyleLSTM, StyleTransformer, build_model, count_params
from .sample import generate
from .train import TrainConfig, autocast, pick_device, train

GEN_MODES = {"A": "label", "B": "label", "C": "encoder", "D": "prompt",
             "B0": "label"}
DEFAULT_PAIRS = [("B", "A"), ("B", "C"), ("B", "D"), ("C", "D"), ("C", "A"), ("D", "A")]
SCORER_SIZE = dict(d_model=256, n_layers=6, n_heads=8)      # ~4.8M params


@dataclass
class RunConfig:
    data_root: str = "data"
    out_dir: str = "runs/v3"
    seed: int = 0
    # data
    named: list | None = None          # explicit composers; None = top n_named by pieces
    n_named: int = 4
    held_out: str | None = None        # default: highest-ranked composer not named
    max_shift: int = 3                 # transposition augmentation, semitones
    chunk_len: int = 1024
    ref_len: int = 128                 # D's reference bars
    judge_len: int = 512
    # training
    batch_size: int = 16
    num_workers: int | None = None     # None = one per CPU core, up to 8 (2 on free Colab)
    lr: float = 3e-4
    warmup_steps: int = 500
    judge_steps: int = 6000
    scorer_steps: int = 10000
    eval_every: int = 500
    eval_batches: int = 25
    patience: int = 4
    overrides: dict = field(default_factory=dict)   # per-model overrides: {"A": {...}, "S": {...}}
    # evaluation
    n_test_chunks: int = 400
    prompt_len: int = 320              # ~8 bars of starting clip
    gen_len: int = 500
    temperature: float = 1.0
    top_p: float = 0.95
    n_prompts: int = 32                # per composer
    gen_batch: int = 64
    guidance_grid: tuple = (0.0, 1.0, 1.5, 2.0, 3.0, 4.0)
    style_k: int = 4                   # example clips per style summary (C)
    vote_clips: int = 8                # clips per recording for piece-level scorer accuracy
    n_boot: int = 2000                 # bootstrap resamples for confidence intervals
    listening_per_composer: int = 3    # generated questions per composer (+1 real control)


@dataclass
class Ctx:
    cfg: RunConfig
    out: Path
    plan: D.ComposerPlan
    tok: object
    vocab: D.Vocab
    pieces: list
    device: torch.device

    def split(self, split, styles=None):
        return D.select(self.pieces, split, styles)

    @property
    def named_ids(self):
        return list(range(len(self.plan.named)))

    @property
    def short(self):
        return [n.split()[-1] for n in self.plan.named]


def _seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _save_json(obj, path):
    path = Path(path)
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    pending.replace(path)


# =========================================================================== 1. data
def prepare(cfg: RunConfig, csv_path: str | None = None) -> Ctx:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _save_json(asdict(cfg), out / "run_config.json")
    _seed(cfg.seed)
    csv = Path(csv_path) if csv_path else D.download_maestro(cfg.data_root)
    df = pd.read_csv(csv)
    plan = D.plan_composers(df, cfg.n_named, cfg.held_out,
                            list(cfg.named) if cfg.named else None)
    plan.counts.to_csv(out / "composer_counts.csv")
    print("named:", plan.named, "| held out:", plan.held_out)

    tok = D.build_tokenizer()
    vocab = D.Vocab.from_tokenizer(tok, cfg.max_shift)
    pieces = D.tokenize_corpus(df, csv.parent, tok, plan, cache=out / "pieces.pkl")
    moved = _fill_empty_validation(pieces, plan, cfg)
    if moved:
        _save_json(moved, out / "validation_from_train.json")
    ctx = Ctx(cfg, out, plan, tok, vocab, pieces, pick_device())

    rows = []
    for split in ("train", "validation", "test"):
        for s, name in enumerate(plan.style_names + [f"held-out: {plan.held_out}"]):
            sid = s if s < plan.n_styles else -1
            ps = [p for p in pieces if p.split == split and p.style == sid]
            rows.append({"split": split, "style": name, "recordings": len(ps),
                         "pieces": len({p.title for p in ps}),
                         "hours_tokens_M": round(sum(len(p.ids) for p in ps) / 1e6, 2)})
    stats = pd.DataFrame(rows)
    stats.to_csv(out / "data_stats.csv", index=False)
    print(stats.pivot(index="style", columns="split", values="recordings")
          .rename(columns=lambda c: f"{c} recordings").to_string())
    empty = stats[(stats.recordings == 0) & ~stats["style"].str.startswith("held-out")
                  & (stats["style"] != D.OTHER)]
    if len(empty):
        raise ValueError("these composer/split combinations have no recordings; pick other "
                         f"composers:\n{empty[['split', 'style']].to_string(index=False)}")
    print(f"vocab {vocab.size} tokens | device {ctx.device}")
    return ctx


def _fill_empty_validation(pieces, plan, cfg) -> dict:
    """MAESTRO has no validation recordings for some composers (e.g. Debussy). For any
    named composer without one, move ~10% of its training *pieces* (min 2, every
    recording of a moved title) into validation. Validation only drives early stopping
    and checkpoint choice; the test split, which all reported numbers use, is untouched.
    Deterministic given the seed; applied after loading the token cache."""
    moved = {}
    for s, name in enumerate(plan.named):
        if any(p.split == "validation" and p.style == s for p in pieces):
            continue
        titles = sorted({p.title for p in pieces if p.split == "train" and p.style == s})
        random.Random(cfg.seed).shuffle(titles)
        take = set(titles[: max(2, round(0.1 * len(titles)))])
        if len(take) >= len(titles):
            raise ValueError(f"{name} has too few training pieces to carve out validation")
        for p in pieces:
            if p.style == s and p.split == "train" and p.title in take:
                p.split = "validation"
        moved[name] = sorted(take)
        n_rec = sum(p.style == s and p.split == "validation" for p in pieces)
        print(f"{name}: no validation recordings in MAESTRO -> moved {len(take)} training "
              f"pieces ({n_rec} recordings) to validation")
    return moved


def _loader(ds, cfg, shuffle=False):
    import os
    nw = cfg.num_workers if cfg.num_workers is not None else min(8, os.cpu_count() or 2)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle,
                      num_workers=nw, pin_memory=torch.cuda.is_available(),
                      persistent_workers=nw > 0)


def _tcfg(cfg: RunConfig, steps, path) -> TrainConfig:
    return TrainConfig(lr=cfg.lr, warmup_steps=min(cfg.warmup_steps, steps // 5), max_steps=steps,
                       eval_every=cfg.eval_every, eval_batches=cfg.eval_batches,
                       patience=cfg.patience, ckpt_path=str(path),
                       log_every=max(1, cfg.eval_every // 5))


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck["cfg"]
    cls = {"TransformerConfig": StyleTransformer, "LSTMConfig": StyleLSTM,
           "JudgeConfig": Judge}[type(c).__name__]
    m = cls(c)
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


# =========================================================================== 2. classifiers
def _train_classifier(ctx: Ctx, tag: str, size: dict, steps: int) -> Judge:
    cfg, out = ctx.cfg, ctx.out
    path = out / f"{tag}.pt"
    nc = len(ctx.plan.named)
    if not (path.is_file() and (out / f"{tag}_history.json").is_file()):
        _seed(cfg.seed + (0 if tag == "J" else 11))
        m = build_model("J", ctx.vocab.size, pad_id=ctx.vocab.pad, n_classes=nc,
                        context=cfg.judge_len, **{**size, **cfg.overrides.get(tag, {})})
        print(f"{tag}: {count_params(m):,} params")
        tr = D.JudgeClips(ctx.split("train", ctx.named_ids), ctx.vocab, nc,
                          cfg.batch_size * cfg.eval_every, cfg.judge_len, augment=True)
        va = D.JudgeClips(ctx.split("validation", ctx.named_ids), ctx.vocab, nc,
                          cfg.batch_size * cfg.eval_batches, cfg.judge_len, fixed=True, seed=1)
        res = train(m, _loader(tr, cfg, True), _loader(va, cfg), _tcfg(cfg, steps, path),
                    ctx.device, resume_path=str(out / f"{tag}_state.pt"))
        res["params"] = count_params(m)
        _save_json(res, out / f"{tag}_history.json")
    m = load_model(path, ctx.device)

    rp = out / f"{tag}_test.json"
    if not rp.exists():
        _save_json(_classifier_test(ctx, m, tag), rp)
    r = json.loads(rp.read_text())
    flag = "PASS" if r["clip_acc"] >= 0.6 else "BELOW 60% - treat style scores with caution"
    print(f"{tag} on real test music: clip {r['clip_acc']:.1%}, piece (vote of "
          f"{cfg.vote_clips}) {r['piece_acc']:.1%}, chance {r['chance']:.0%} -> {flag}")
    print("  per composer (clip):", {k: f"{v:.0%}" for k, v in r["per_composer_clip"].items()})
    return m


@torch.no_grad()
def _classifier_test(ctx: Ctx, model: Judge, tag: str) -> dict:
    """Clip-level accuracy (each 512-token clip on its own) and piece-level accuracy
    (mean logits over `vote_clips` clips of each test recording)."""
    cfg = ctx.cfg
    g = torch.Generator().manual_seed(2)
    clip_true, clip_pred, piece_true, piece_pred = [], [], [], []
    for c in ctx.named_ids:
        for p in ctx.split("test", [c]):
            clips = np.stack([D.window(p, cfg.judge_len, g, bar_aligned=False)
                              for _ in range(cfg.vote_clips)]).astype(np.int64)
            with autocast(ctx.device):
                logits = model(torch.as_tensor(clips, device=ctx.device)).float()
            clip_pred += logits.argmax(-1).cpu().tolist()
            clip_true += [c] * len(clips)
            piece_pred.append(int(logits.mean(0).argmax()))
            piece_true.append(c)
    ct, cp = np.array(clip_true), np.array(clip_pred)
    cm = pd.crosstab(pd.Series([ctx.short[i] for i in ct], name="true"),
                     pd.Series([ctx.short[i] for i in cp], name="pred"))
    cm.to_csv(ctx.out / f"{tag}_test_confusion.csv")
    nc = len(ctx.named_ids)
    return {"clip_acc": float((ct == cp).mean()),
            "piece_acc": float((np.array(piece_true) == np.array(piece_pred)).mean()),
            "n_test_recordings": len(piece_true), "chance": 1 / nc,
            "per_composer_clip": {ctx.short[c]: float((cp[ct == c] == c).mean()) for c in range(nc)}}


def train_judge(ctx: Ctx) -> Judge:
    """J: the small encoder from the proposal. Its style summary conditions model C."""
    return _train_classifier(ctx, "J", {}, ctx.cfg.judge_steps)


def train_scorer(ctx: Ctx) -> Judge:
    """S: an independent, larger classifier used only to score outputs, so model C is
    not graded by the network that steers it."""
    return _train_classifier(ctx, "S", SCORER_SIZE, ctx.cfg.scorer_steps)


# =========================================================================== 3. banks
@dataclass
class Banks:
    train: D.StyleBank          # J embeddings, seen styles (C summaries, D bars)
    held_ref: D.StyleBank       # held-out composer, pieces used for conditioning (J embeddings)
    held_eval: list             # held-out composer, disjoint pieces used for scoring
    score_named: np.ndarray     # (n_named, D) scorer centroids from train pieces
    score_held: np.ndarray      # (D,) scorer centroid of held_eval pieces
    score_held_real: np.ndarray # (N, D) scorer embeddings of real held_ref clips (upper bound)


@torch.no_grad()
def _embed(model, pieces, clip_len, n_clips, device, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for p in pieces:
        clips = np.stack([D.window(p, clip_len, g, bar_aligned=False)
                          for _ in range(n_clips)]).astype(np.int64)
        out.append(model.embed(torch.as_tensor(clips, device=device)).float().cpu().numpy())
    return np.concatenate(out)


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-8)


def build_banks(ctx: Ctx, judge: Judge, scorer: Judge) -> Banks:
    cfg = ctx.cfg
    _seed(cfg.seed)
    train_bank = D.StyleBank(ctx.split("train"))
    train_bank.compute_embeddings(judge, device=ctx.device, clip_len=cfg.judge_len)
    held = [p for p in ctx.pieces if p.style == -1]
    titles = sorted({p.title for p in held})
    random.Random(cfg.seed).shuffle(titles)
    ref_titles = set(titles[: max(1, len(titles) // 2)])   # split by piece, not recording
    ref = D.StyleBank([p for p in held if p.title in ref_titles])
    ref.compute_embeddings(judge, device=ctx.device, clip_len=cfg.judge_len)
    ev = [p for p in held if p.title not in ref_titles] or held

    named = np.stack([_unit(_embed(scorer, ctx.split("train", [c]), cfg.judge_len, 4,
                                   ctx.device, 10 + c).mean(0)) for c in ctx.named_ids])
    held_c = _unit(_embed(scorer, ev, cfg.judge_len, 4, ctx.device, 20).mean(0))
    held_real = _embed(scorer, ref.groups[-1], cfg.judge_len, 4, ctx.device, 21)
    print(f"held-out '{ctx.plan.held_out}': {len(ref_titles)} reference pieces, "
          f"{len(titles) - len(ref_titles)} evaluation pieces")
    return Banks(train_bank, ref, ev, named, held_c, held_real)


# =========================================================================== 4. evaluation
def music_stats(ids: np.ndarray, vocab: D.Vocab) -> dict:
    pitches = [vocab.pitch_of[i] for i in ids.tolist() if i in vocab.pitch_of]
    bars = int((ids == vocab.bar).sum())
    if not pitches:
        return {"pitch_range": 0, "mean_pitch": np.nan, "notes_per_bar": 0.0, "repetition": np.nan}
    grams = [tuple(pitches[i:i + 4]) for i in range(len(pitches) - 3)]
    rep = 1 - len(set(grams)) / len(grams) if grams else np.nan
    return {"pitch_range": max(pitches) - min(pitches), "mean_pitch": float(np.mean(pitches)),
            "notes_per_bar": len(pitches) / max(1, bars), "repetition": rep}


class Boot:
    """Cluster bootstrap over starting clips: every generation made from the same prompt
    is resampled together, so CIs reflect the number of prompts, not of generations.
    Rows from different models/conditions that share prompts give *paired* differences."""

    def __init__(self, groups: np.ndarray, n_boot: int, seed: int = 0):
        self.groups = groups
        self.uniq, self.inv = np.unique(groups, return_inverse=True)
        rng = np.random.default_rng(seed)
        self.draws = rng.integers(0, len(self.uniq), (n_boot, len(self.uniq)))

    def ci(self, values: np.ndarray, mask: np.ndarray | None = None):
        v = values.astype(float)
        m = np.ones_like(v, bool) if mask is None else mask
        s = np.bincount(self.inv[m], v[m], len(self.uniq))
        n = np.bincount(self.inv[m], None, len(self.uniq))
        est = s.sum() / max(n.sum(), 1)
        bs = s[self.draws].sum(1) / np.maximum(n[self.draws].sum(1), 1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return float(est), float(lo), float(hi)


def _fmt(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


@torch.no_grad()
def test_loss(ctx: Ctx, model, name, banks) -> dict:
    """Per-token NLL on identical test windows for every model (D also sees its
    reference bars, but is scored on the same target tokens)."""
    cfg = ctx.cfg
    body = cfg.chunk_len - cfg.ref_len - 1
    ds = D.GeneratorChunks(ctx.split("test"), ctx.vocab, GEN_MODES[name], cfg.n_test_chunks,
                           cfg.chunk_len, banks.train, cfg.ref_len, fixed=True, seed=3,
                           eval_len=body)
    per_chunk = []
    for b in DataLoader(ds, batch_size=cfg.batch_size):
        b = {k: v.to(ctx.device) for k, v in b.items()}
        with autocast(ctx.device):
            for i in range(len(b["tokens"])):
                one = {k: v[i:i + 1] for k, v in b.items()}
                tot = model.loss(one["tokens"], one.get("style_id"), one.get("style_vec"),
                                 one.get("loss_mask"), reduction="sum").item()
                mask = one.get("loss_mask", torch.ones_like(one["tokens"], dtype=torch.bool))
                per_chunk.append((tot, int((mask & (one["tokens"] != ctx.vocab.pad)).sum())))
    tot, cnt = np.array(per_chunk).T
    nll = tot.sum() / cnt.sum()
    bt = Boot(np.arange(len(tot)), cfg.n_boot)
    lo, hi = np.percentile(tot[bt.draws].sum(1) / cnt[bt.draws].sum(1), [2.5, 97.5])
    return {"model": name, "test_nll": float(nll), "nll_lo": float(lo), "nll_hi": float(hi),
            "test_ppl": float(np.exp(nll)), "_per_chunk": (tot, cnt)}


def _prompts(ctx: Ctx):
    """n_prompts fixed starting clips per named composer from test pieces:
    list of (composer, ids, piece uid)."""
    g = torch.Generator().manual_seed(4)
    rows = []
    for c in ctx.named_ids:
        ps = ctx.split("test", [c])
        for k in range(ctx.cfg.n_prompts):
            p = ps[k % len(ps)]
            rows.append((c, D.window(p, ctx.cfg.prompt_len, g).astype(np.int64), p.uid))
    return rows


@torch.no_grad()
def _generate(ctx: Ctx, model, name, prompts, requests, guidance, banks: Banks, seed=0,
              clip_guidance: float = 0.0, ref_guidance: bool = False):
    """prompts: list of arrays; requests: style ids or 'held'. Returns (N, gen_len).
    v3: D supports guidance (its "no style" branch masks the reference) and every model
    supports clip-free guidance (see sample.generate)."""
    cfg = ctx.cfg
    g = torch.Generator().manual_seed(1000 + seed)
    outs = []
    mode = GEN_MODES[name]
    for i in range(0, len(prompts), cfg.gen_batch):
        P = torch.as_tensor(np.stack(prompts[i:i + cfg.gen_batch]), device=ctx.device)
        R = requests[i:i + cfg.gen_batch]
        kw = {"clip_guidance": clip_guidance}
        if mode == "label":
            kw["style_id"] = torch.tensor([ctx.plan.n_styles - 1 if r == "held" else int(r)
                                           for r in R], device=ctx.device)
        elif mode == "encoder":
            vs = [(banks.held_ref.style_vec(-1, cfg.style_k, g=g) if r == "held"
                   else banks.train.style_vec(int(r), cfg.style_k, g=g)) for r in R]
            kw["style_vec"] = torch.as_tensor(np.stack(vs), device=ctx.device)
        else:
            refs = [(banks.held_ref.ref_bars(-1, cfg.ref_len, g=g) if r == "held"
                     else banks.train.ref_bars(int(r), cfg.ref_len, g=g)).astype(np.int64)
                    for r in R]
            ref = torch.as_tensor(np.stack(refs), device=ctx.device)
            bos = torch.full((len(R), 1), ctx.vocab.bos, device=ctx.device)
            if ref_guidance and guidance != 1.0:
                kw["uncond_prompt"] = torch.cat([torch.full_like(ref, ctx.vocab.mask), bos, P], 1)
            kw["free_prompt"] = torch.cat([ref, bos], 1)
            P = torch.cat([ref, bos, P], 1)
        torch.manual_seed(2000 + seed + i)
        outs.append(generate(model, P, cfg.gen_len, temperature=cfg.temperature, top_p=cfg.top_p,
                             guidance=guidance, banned_ids=ctx.vocab.banned, **kw).cpu())
    return torch.cat(outs).numpy()


@torch.no_grad()
def _score(ctx, scorer, gens):
    t = torch.as_tensor(gens, device=ctx.device)
    embs, preds = [], []
    for i in range(0, len(t), 128):
        e = scorer.embed(t[i:i + 128])
        embs.append(e.float().cpu())
        preds.append(scorer.classifier(e).argmax(-1).cpu())
    return torch.cat(preds).numpy(), torch.cat(embs).numpy()


def _cached_gen(ctx, path, fn):
    if path.exists():
        return np.load(path)
    g = fn()
    np.save(path, g)
    return g


def evaluate(ctx: Ctx, scorer: Judge, banks: Banks, models=("A", "B", "C", "D"), *,
             pairs=None, curve_models=("A", "B", "C"), clip_free=None,
             title: str = "Results (v3)", extra_sections=(), ref_guidance=False) -> dict:
    """Evaluation options:
    pairs         list of (a, b) for paired style-accuracy differences
    curve_models  models in the style-strength (guidance) curve
    clip_free     {"models": (...), "guidance": (...), "values": (...)}: clip-free guidance sweep
    extra_sections [(heading, DataFrame or text)] appended to results.md"""
    cfg, out, names = ctx.cfg, ctx.out, ctx.short
    res_dir, gen_dir = out / "results", out / "generations"
    res_dir.mkdir(exist_ok=True)
    gen_dir.mkdir(exist_ok=True)
    prompts = _prompts(ctx)
    loaded = {m: load_model(out / f"{m}.pt", ctx.device) for m in models}

    # --- RQ1: test loss, with paired CI for each model vs B ------------------------
    loss_rows = [test_loss(ctx, loaded[m], m, banks) for m in models]
    per = {r["model"]: r.pop("_per_chunk") for r in loss_rows}
    for r in loss_rows:
        r["params"] = count_params(loaded[r["model"]])
    loss_df = pd.DataFrame(loss_rows)
    loss_df.to_csv(res_dir / "test_loss.csv", index=False)
    if "B" in per:
        bt = Boot(np.arange(len(per["B"][0])), cfg.n_boot)
        diffs = []
        for m in models:
            if m == "B":
                continue
            d = per[m][0] / per[m][1] - per["B"][0] / per["B"][1]   # per-chunk NLL difference
            diffs.append({"comparison": f"{m} - B", "nll_diff": _fmt(bt.ci(d))})
        pd.DataFrame(diffs, columns=["comparison", "nll_diff"]).to_csv(
            res_dir / "test_loss_paired.csv", index=False)
    print(loss_df.to_string(index=False))

    # --- full grid: every prompt composer x every requested composer --------------
    grid_p, grid_c, grid_r, grid_g = [], [], [], []
    for k, (c, ids, _) in enumerate(prompts):
        for r in ctx.named_ids:
            grid_p.append(ids)
            grid_c.append(c)
            grid_r.append(r)
            grid_g.append(k)
    grid_c, grid_r, grid_g = map(np.array, (grid_c, grid_r, grid_g))
    boot = Boot(grid_g, cfg.n_boot)
    matched, mism = grid_c == grid_r, grid_c != grid_r

    style_rows, clip_rows, conf, gens_by, hit_by = [], [], {}, {}, {}
    for m in models:
        gens = _cached_gen(ctx, gen_dir / f"{m}_grid.npy",
                           lambda: _generate(ctx, loaded[m], m, grid_p, list(grid_r), 1.0, banks))
        gens_by[m] = gens
        pred, _ = _score(ctx, scorer, gens)
        hit = pred == grid_r
        hit_by[m] = hit
        style_rows.append({"model": m, "all": _fmt(boot.ci(hit)),
                           "matched": _fmt(boot.ci(hit, matched)),
                           "mismatched": _fmt(boot.ci(hit, mism))})
        clip_rows.append({"model": m, "style_wins": _fmt(boot.ci(hit, mism)),
                          "clip_wins": _fmt(boot.ci(pred == grid_c, mism)),
                          "neither": _fmt(boot.ci((pred != grid_r) & (pred != grid_c), mism))})
        counts = np.zeros((len(names), len(names)))
        np.add.at(counts, (grid_r, pred), 1)
        conf[m] = pd.DataFrame(counts / counts.sum(1, keepdims=True).clip(min=1),
                               index=pd.Index(names, name="requested"),
                               columns=pd.Index(names, name="scorer says"))
        conf[m].to_csv(res_dir / f"confusion_{m}.csv")
    style_df, clip_df = pd.DataFrame(style_rows), pd.DataFrame(clip_rows)
    style_df.to_csv(res_dir / "style_accuracy.csv", index=False)
    clip_df.to_csv(res_dir / "clip_vs_style.csv", index=False)

    pair_rows = []
    for a, b in (DEFAULT_PAIRS if pairs is None else pairs):
        if a in hit_by and b in hit_by:
            d = hit_by[a].astype(float) - hit_by[b].astype(float)
            lo_hi = boot.ci(d, mism)
            pair_rows.append({"comparison": f"{a} - {b}", "mismatched_diff": _fmt(lo_hi),
                              "matched_diff": _fmt(boot.ci(d, matched)),
                              "significant_mismatched": lo_hi[1] > 0 or lo_hi[2] < 0})
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(res_dir / "style_accuracy_paired.csv", index=False)
    print("style accuracy, 95% CI over starting clips"); print(style_df.to_string(index=False))
    print("paired differences"); print(pair_df.to_string(index=False))

    # --- music statistics: matched generations vs real test music ----------------
    g = torch.Generator().manual_seed(5)
    stat_rows = []
    for c in ctx.named_ids:
        ps = ctx.split("test", [c])
        for k in range(cfg.n_prompts * 2):
            s = music_stats(D.window(ps[k % len(ps)], cfg.gen_len, g, bar_aligned=False), ctx.vocab)
            stat_rows.append({"source": "real", "composer": names[c], **s})
    for m in models:
        for i in np.flatnonzero(matched):
            stat_rows.append({"source": m, "composer": names[grid_r[i]],
                              **music_stats(gens_by[m][i], ctx.vocab)})
    stats = pd.DataFrame(stat_rows)
    stats_mean = stats.groupby(["composer", "source"]).mean(numeric_only=True).round(3)
    stats_mean.to_csv(res_dir / "music_stats.csv")
    cols = ["pitch_range", "mean_pitch", "notes_per_bar", "repetition"]
    real = stats[stats.source == "real"].groupby("composer")[cols].mean()
    scale = stats[stats.source == "real"][cols].std().replace(0, np.nan)
    gap_rows = []
    for m in models:
        gm = stats[stats.source == m].groupby("composer")[cols].mean()
        gap = ((gm - real).abs() / scale).mean()
        gap_rows.append({"model": m, **gap.round(3).to_dict(), "mean_gap": round(float(gap.mean()), 3)})
    gap_df = pd.DataFrame(gap_rows)
    gap_df.to_csv(res_dir / "music_stats_gap.csv", index=False)

    # --- style-strength curve (mismatched requests) --------------------------------
    curve_rows = []
    mi = np.flatnonzero(mism)
    cboot = Boot(grid_g[mi], cfg.n_boot)
    for m in [x for x in curve_models if x in models]:
        for w in cfg.guidance_grid:
            if w == 1.0:
                gens = gens_by[m][mi]
            else:
                gens = _cached_gen(ctx, gen_dir / f"{m}_guidance_{w}.npy",
                                   lambda: _generate(ctx, loaded[m], m, [grid_p[i] for i in mi],
                                                     list(grid_r[mi]), w, banks, seed=int(w * 10),
                                                     ref_guidance=ref_guidance))
            pred, _ = _score(ctx, scorer, gens)
            sa, ca = cboot.ci(pred == grid_r[mi]), cboot.ci(pred == grid_c[mi])
            rep = np.array([music_stats(x, ctx.vocab)["repetition"] for x in gens])
            curve_rows.append({"model": m, "guidance": w, "style_acc": sa[0], "style_lo": sa[1],
                               "style_hi": sa[2], "clip_wins": ca[0], "clip_lo": ca[1],
                               "clip_hi": ca[2], "repetition": float(np.nanmean(rep))})
    curve_df = pd.DataFrame(curve_rows)
    curve_df.to_csv(res_dir / "style_strength_curve.csv", index=False)

    # --- v3: clip-free guidance sweep (mismatched requests) ------------------------------
    free_rows = []
    if clip_free:
        for m in [x for x in clip_free["models"] if x in models]:
            for w in clip_free["guidance"]:
                for a in (0.0, *clip_free["values"]):
                    if a == 0.0 and w == 1.0:
                        gens = gens_by[m][mi]
                    else:
                        tag = f"{m}_guidance_{w}" + (f"_free_{a}" if a else "")
                        gens = _cached_gen(ctx, gen_dir / f"{tag}.npy",
                                           lambda: _generate(ctx, loaded[m], m, [grid_p[i] for i in mi],
                                                             list(grid_r[mi]), w, banks,
                                                             seed=int(w * 10), clip_guidance=a,
                                                             ref_guidance=ref_guidance))
                    pred, _ = _score(ctx, scorer, gens)
                    sa, ca = cboot.ci(pred == grid_r[mi]), cboot.ci(pred == grid_c[mi])
                    rep = np.array([music_stats(x, ctx.vocab)["repetition"] for x in gens])
                    free_rows.append({"model": m, "guidance": w, "clip_free": a,
                                      "style_acc": _fmt(sa), "clip_wins": _fmt(ca),
                                      "repetition": round(float(np.nanmean(rep)), 3)})
    free_df = pd.DataFrame(free_rows)
    if len(free_df):
        free_df.to_csv(res_dir / "clip_free_guidance.csv", index=False)

    # --- RQ3: held-out composer -------------------------------------------------------
    # margin = cos(output, held-out centroid) - max over named composers of cos(output, theirs)
    # > 0 means the scorer places the output nearer the held-out composer than any named one.
    def margin(emb):
        return emb @ banks.score_held - (emb @ banks.score_named.T).max(1)

    hp = [ids for _, ids, _ in prompts]
    hg = np.arange(len(hp))
    hboot = Boot(hg, cfg.n_boot)
    held_rows = [{"model": "real held-out music", "condition": "-",
                  "margin": _fmt(Boot(np.arange(len(banks.score_held_real)), cfg.n_boot)
                                 .ci(margin(banks.score_held_real))),
                  "shift_vs_baseline": ""}]
    plans = {"C": ("held-out style summary", "held", 1.0, "no style (null)", None, 0.0),
             "D": ("held-out reference bars", "held", 1.0, "reference = prompt's composer", None, 1.0)}
    for m in [x for x in ("C", "D") if x in models]:
        lab, req, w, blab, breq, bw = plans[m]
        own = [c for c, _, _ in prompts]
        e1 = _score(ctx, scorer, _cached_gen(ctx, gen_dir / f"{m}_heldout.npy",
                    lambda: _generate(ctx, loaded[m], m, hp, [req] * len(hp), w, banks, seed=77)))[1]
        e0 = _score(ctx, scorer, _cached_gen(ctx, gen_dir / f"{m}_heldout_baseline.npy",
                    lambda: _generate(ctx, loaded[m], m, hp, own, bw, banks, seed=77)))[1]
        m1, m0 = margin(e1), margin(e0)
        sh = hboot.ci(m1 - m0)
        held_rows += [{"model": m, "condition": lab, "margin": _fmt(hboot.ci(m1)),
                       "shift_vs_baseline": _fmt(sh) + (" *" if sh[1] > 0 or sh[2] < 0 else "")},
                      {"model": m, "condition": blab, "margin": _fmt(hboot.ci(m0)),
                       "shift_vs_baseline": "(baseline)"}]
    held_df = pd.DataFrame(held_rows)
    held_df.to_csv(res_dir / "held_out.csv", index=False)
    print(f"held-out composer: {ctx.plan.held_out}"); print(held_df.to_string(index=False))

    # --- listening test ----------------------------------------------------------------
    acc_all = {m: hit_by[m].mean() for m in models}
    best = max(acc_all, key=acc_all.get)
    _listening_pack(ctx, gens_by[best], grid_c, grid_r, prompts, best)

    scorer_test = json.loads((out / "S_test.json").read_text())
    results = {"loss": loss_df, "style": style_df, "paired": pair_df, "clip_vs_style": clip_df,
               "confusion": conf, "music_stats": stats_mean, "music_gap": gap_df,
               "curve": curve_df, "held_out": held_df, "best_model": best,
               "scorer_test": scorer_test, "clip_free": free_df, "title": title,
               "extra_sections": list(extra_sections)}
    _plots(ctx, results)
    _report(ctx, results)
    return results


def _listening_pack(ctx: Ctx, gens, grid_c, grid_r, prompts, best):
    """Two-choice test (as in Yao & Chen 2025): each question plays a clip and one real
    reference clip from each of two composers; the listener picks which composer the
    clip is by (chance 50%). Generated clips use matched requests from the best model;
    one real clip per composer is included as a control."""
    d = ctx.out / "listening_test"
    d.mkdir(exist_ok=True)
    rng = random.Random(ctx.cfg.seed)
    g = torch.Generator().manual_seed(6)
    nc, L = len(ctx.named_ids), ctx.cfg.gen_len
    grid_prompt_uid = np.repeat([u for _, _, u in prompts], nc)
    items = []
    for c in ctx.named_ids:
        idx = np.flatnonzero((grid_c == c) & (grid_r == c))
        for i in idx[:: max(1, len(idx) // ctx.cfg.listening_per_composer)][:ctx.cfg.listening_per_composer]:
            items.append((f"model {best}", c, gens[i], grid_prompt_uid[i]))
        ps = ctx.split("test", [c])
        p = ps[-1]
        items.append(("real", c, D.window(p, L, g), p.uid))
    rng.shuffle(items)

    def ref_clip(c, avoid_uid):
        ps = [p for p in ctx.split("test", [c]) if p.uid != avoid_uid] or ctx.split("test", [c])
        return D.window(ps[rng.randrange(len(ps))], L, g)

    def dump(ids, fn):
        ids = [int(x) for x in ids if int(x) not in ctx.vocab.banned]
        ctx.tok.decode([ids]).dump_midi(str(d / fn))

    key = []
    for n, (source, c, ids, uid) in enumerate(items, 1):
        foil = rng.choice([x for x in ctx.named_ids if x != c])
        pair = [c, foil]
        rng.shuffle(pair)
        dump(ids, f"q{n:02d}_clip.mid")
        dump(ref_clip(pair[0], uid), f"q{n:02d}_A.mid")
        dump(ref_clip(pair[1], uid), f"q{n:02d}_B.mid")
        key.append({"question": n, "source": source, "composer": ctx.plan.named[c],
                    "A_is": ctx.plan.named[pair[0]], "B_is": ctx.plan.named[pair[1]],
                    "correct": "A" if pair[0] == c else "B"})
    pd.DataFrame(key).to_csv(d / "answer_key.csv", index=False)
    pd.DataFrame({"question": [k["question"] for k in key], "answer (A or B)": ""}).to_csv(
        d / "answer_sheet.csv", index=False)
    (d / "INSTRUCTIONS.txt").write_text(
        "For each question, listen to qNN_A.mid and qNN_B.mid (real music by two different\n"
        "composers), then to qNN_clip.mid. Write A or B for the composer the clip sounds\n"
        "like. Don't open answer_key.csv. Chance is 50%.\n")


def _plots(ctx, r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = ctx.out / "results"
    ms = list(r["confusion"])
    fig, axes = plt.subplots(1, len(ms), figsize=(4 * len(ms), 3.8))
    for ax, m in zip(np.atleast_1d(axes), ms):
        cm = r["confusion"][m]
        ax.imshow(cm.values, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(cm.columns)), list(cm.columns), rotation=45)
        ax.set_yticks(range(len(cm.index)), list(cm.index))
        for (i, j), v in np.ndenumerate(cm.values):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.5 else "black")
        ax.set_title(f"Model {m}")
        ax.set_xlabel("scorer says")
        ax.set_ylabel("requested")
    fig.tight_layout()
    fig.savefig(res / "confusion.png", dpi=150)
    plt.close(fig)

    c = r["curve"]
    if len(c):
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        for k, (m, g) in enumerate(c.groupby("model")):
            col = f"C{k}"
            ax.plot(g.guidance, g.style_acc, marker="o", color=col, label=f"{m} style wins")
            ax.fill_between(g.guidance, g.style_lo, g.style_hi, color=col, alpha=0.15)
            ax.plot(g.guidance, g.clip_wins, marker="x", ls="--", color=col, alpha=0.6,
                    label=f"{m} clip wins")
        ax.axhline(1 / len(ctx.plan.named), color="grey", lw=0.8, ls=":")
        ax.set_xlabel("guidance (style strength)")
        ax.set_ylabel("fraction of mismatched requests")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(res / "style_strength_curve.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for m in ms:
        hp = ctx.out / f"{m}_history.json"
        if hp.exists():
            h = json.loads(hp.read_text())["history"]
            ax.plot([x["step"] for x in h], [x["val_loss"] for x in h], marker=".", label=m)
    ax.set_xlabel("step")
    ax.set_ylabel("validation loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(res / "training_curves.png", dpi=150)
    plt.close(fig)


def _md(df):
    try:
        return df.to_markdown(index=False, floatfmt=".3f")
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"


def _report(ctx, r):
    s = r["scorer_test"]
    j = json.loads((ctx.out / "J_test.json").read_text())
    loss = r["loss"].copy()
    loss["test_nll"] = [f"{a:.3f} [{b:.3f}, {c:.3f}]" for a, b, c in
                        zip(loss.test_nll, loss.nll_lo, loss.nll_hi)]
    loss = loss.drop(columns=["nll_lo", "nll_hi"])
    paired_loss = ctx.out / "results" / "test_loss_paired.csv"
    lines = [
        f"# {r['title']}", "",
        f"Named composers: {', '.join(ctx.plan.named)}. Held out: {ctx.plan.held_out}.", "",
        "All intervals are 95% bootstrap CIs over starting clips (or test chunks for loss).", "",
        "## Classifiers on real test music",
        f"- Scorer S (used for all style scores): clip {s['clip_acc']:.1%}, piece-level vote "
        f"{s['piece_acc']:.1%}, chance {s['chance']:.0%} — "
        f"{'passes' if s['clip_acc'] >= 0.6 else 'does NOT pass'} the 60% bar. "
        f"Per composer: {', '.join(f'{k} {v:.0%}' for k, v in s['per_composer_clip'].items())}.",
        f"- Judge J (steers model C only): clip {j['clip_acc']:.1%}, piece {j['piece_acc']:.1%}.", "",
        "## RQ1 - test loss (same target tokens for every model)", _md(loss), "",
    ]
    if paired_loss.exists():
        lines += ["Paired per-chunk NLL difference vs B (negative = better than B):",
                  _md(pd.read_csv(paired_loss)), ""]
    lines += [
        "## RQ2 - style accuracy (scorer on generated part only, guidance 1.0)", _md(r["style"]), "",
        "Paired differences (same starting clips; CI excluding 0 = significant):",
        _md(r["paired"]), "",
        "## Clip vs style (prompt from one composer, request another)", _md(r["clip_vs_style"]), "",
        "## Style-strength curve (mismatched requests)",
        _md(r["curve"].reindex(columns=["model", "guidance", "style_acc", "style_lo",
                                       "style_hi", "clip_wins", "repetition"])), "",
    ]
    if len(r.get("clip_free", [])):
        lines += ["## Clip-free guidance (v3; mismatched requests)",
                  "`clip_free` = a: logits move toward the prediction made WITHOUT the starting "
                  "clip, l = l_c + (g-1)(l_c - l_u) + a(l_free - l_c). a = 0 is ordinary guidance.",
                  _md(r["clip_free"]), ""]
    lines += [
        "## Music-statistic gap to the requested composer (std units, lower = closer)",
        _md(r["music_gap"]), "",
        f"## RQ3 - held-out composer ({ctx.plan.held_out})",
        "Margin = similarity to the held-out composer minus similarity to the closest named "
        "composer (scorer embeddings; held-out centroid from pieces never used for conditioning). "
        "`*` marks a shift vs baseline whose CI excludes 0.", _md(r["held_out"]), "",
        "## Listening test",
        f"`listening_test/`: two-choice questions with clips from model {r['best_model']} plus one "
        "real control per composer. See INSTRUCTIONS.txt; `answer_key.csv` is the key.", "",
        "Figures: `confusion.png`, `style_strength_curve.png`, `training_curves.png`.",
    ]
    for head, body in r.get("extra_sections", []):
        lines += ["", f"## {head}", body if isinstance(body, str) else _md(body)]
    (ctx.out / "results" / "results.md").write_text("\n".join(lines), encoding="utf-8")
