"""Shared v3 experiment: pretrain on Aria, fine-tune, and evaluate on MAESTRO.

    ctx    = prepare_v3(cfg)
    judge, scorer = load_classifiers(ctx)  # train J and S if no compatible artifacts exist
    banks  = build_banks_v3(ctx, judge, scorer)
    base   = pretrain_base(ctx)            # P: plain LM on the Aria pretraining set
    for name in ("B", "C", "D", "A", "B0"):
        finetune_generator(ctx, name, banks, base)
    results = evaluate_v3(ctx, scorer, banks)

Experiment design:
  * P, a transformer with B/C/D's architecture, is pretrained on ~30k Aria-MIDI files by
    composers other than the named four and the held-out one. B, C and D start from P.
  * Training data for every generator = MAESTRO train + Aria files of the named composers.
  * Composer-balanced sampling: `named_frac` of training chunks come from the named
    composers.
  * D gets reference dropout (MASK tokens) so it has a guidance dial like B and C.
  * A (LSTM) and B0 (B's architecture, no pretraining) train from scratch on the same data:
    A keeps RQ1 fair; B - B0 isolates what pretraining adds.
  * Clip-free guidance sweep at generation (see sample.generate).
  * Training state is saved at every evaluation and resumes after a disconnect.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import pandas as pd

from . import data as D
from . import experiment as E
from . import extra_data as X
from .experiment import Banks, Ctx, RunConfig, _loader, _save_json, _seed, load_model
from .models import build_model, count_params
from .train import TrainConfig, train

V3_PAIRS = [("B", "B0"), ("B", "A"), ("B", "C"), ("B", "D"),
            ("C", "D"), ("C", "A"), ("D", "A")]


@dataclass
class RunConfigV3(RunConfig):
    out_dir: str = "runs/v3"
    named: list[str] = field(default_factory=lambda: list(X.NAMED_COMPOSERS))
    held_out: str = "Franz Liszt"
    num_workers: int = 0                   # don't serialize mmap arrays to Windows workers
    overrides: dict = field(default_factory=lambda: {"A": {"d_hidden": 576}})
    extra_path: str = "extra_data/aria_deduped/extra_pieces.pkl"   # fallback if no store
    extra_store: str | None = "extra_data/aria_deduped/token_store"
    use_extra_finetune: bool = True         # add Aria files of the named composers
    named_frac: float = 0.8                 # share of training chunks from named composers
    # pretraining (P)
    pretrain_steps: int = 15000             # ~1 pass over ~250M tokens; early stopping may end sooner
    pretrain_lr: float = 3e-4
    pretrain_patience: int = 6
    # fine-tuning B, C, D from P
    ft_steps: int = 8000
    ft_lr: float = 1e-4
    ft_warmup: int = 200
    # from-scratch models (A, B0) use cfg.lr / cfg.warmup_steps and ft_steps
    d_null_prob: float = 0.12               # D: reference replaced by MASK this often (CFG)
    clip_free: dict = field(default_factory=lambda: {
        "models": ("B", "C"), "guidance": (1.0, 2.0), "values": (0.5, 1.0)})
    aria_pretrain_files: int = 30_000
    aria_token_caps: tuple = (40e6, 250e6, 5e6)  # per composer, pretrain, pretrain validation


@dataclass
class CtxV3(Ctx):
    maestro: list = field(default_factory=list)       # MAESTRO pieces only
    extra_ft: list = field(default_factory=list)      # Aria pieces of the named composers
    pretrain: list = field(default_factory=list)
    pretrain_val: list = field(default_factory=list)


def make_run_config(project_root: Path, *, assets_root: Path | None = None,
                    out_dir: Path | None = None,
                    quick: bool = False) -> RunConfigV3:
    """Resolve local notebook paths and choose the full or quick schedule."""
    assets = (assets_root or project_root).resolve()
    if not assets.is_dir():
        raise FileNotFoundError(f"Assets root does not exist: {assets}")
    aria = assets / "extra_data" / ("aria_deduped_quick" if quick else "aria_deduped")
    out = (out_dir or project_root / "runs" / ("v3_quick" if quick else "v3")).resolve()
    cfg = RunConfigV3(
        data_root=str(assets / "data"), out_dir=str(out),
        extra_path=str(aria / "extra_pieces.pkl"),
        extra_store=str(aria / ("token_store_quick" if quick else "token_store")),
    )
    if quick:
        cfg.aria_pretrain_files = 500
        cfg.aria_token_caps = (5e6, 20e6, 1e6)
        cfg.pretrain_steps, cfg.ft_steps = 300, 200
        cfg.judge_steps, cfg.scorer_steps = 200, 200
        cfg.eval_every, cfg.eval_batches = 100, 5
        cfg.n_prompts, cfg.n_test_chunks, cfg.guidance_grid = 4, 64, (0.0, 1.0, 2.0)
        cfg.clip_free = {"models": ("B",), "guidance": (1.0,), "values": (1.0,)}
    return cfg


def check_v3_run(cfg: RunConfigV3) -> bool:
    """Check inputs and protect existing runs; return whether the Aria store is ready."""
    out = Path(cfg.out_dir)
    saved_cfg = out / "run_config.json"
    if saved_cfg.is_file():
        saved = json.loads(saved_cfg.read_text(encoding="utf-8"))
        if saved != json.loads(json.dumps(asdict(cfg))):
            raise ValueError(f"Settings differ from {saved_cfg}; choose a new output directory")
    elif out.exists() and any(out.iterdir()):
        raise ValueError(f"Output directory is not empty: {out}")
    return cfg.extra_store is not None and X.token_store_ready(Path(cfg.extra_store))


# =========================================================================== 1. data
def setup_v3_data(cfg: RunConfigV3) -> Path:
    """Ensure local dataset inputs exist without creating or starting a training run."""
    csv = D.download_maestro(cfg.data_root)
    if not cfg.extra_store:
        if not Path(cfg.extra_path).is_file():
            raise FileNotFoundError(cfg.extra_path)
        return csv
    store = Path(cfg.extra_store)
    cache = Path(cfg.extra_path).parent
    if X.token_store_ready(store):
        print("Using local Aria token store:", store)
    elif any((cache / name).is_file() for name in ("aria_manifest_final.csv", "aria_manifest.csv")):
        print("Using staged Aria preprocessing cache:", cache)
    else:
        extracted = X.download_aria(X.ExtraDataConfig(root=str(Path(cfg.data_root) / "aria")))
        print("Aria MIDI ready:", extracted)
    return csv


def prepare_v3(cfg: RunConfigV3, csv_path: str | None = None) -> CtxV3:
    base = E.prepare(cfg, csv_path)
    ctx = CtxV3(**{f.name: getattr(base, f.name) for f in fields(Ctx)})
    ctx.maestro = list(base.pieces)

    if cfg.extra_store:
        store = Path(cfg.extra_store)
        cache = Path(cfg.extra_path).parent
        if not X.token_store_ready(store):
            extra_cfg = X.ExtraDataConfig(
                root=str(Path(cfg.data_root) / "aria"),
                cache_dir=str(cache), named=ctx.plan.named, held_out=ctx.plan.held_out,
                n_pretrain_files=cfg.aria_pretrain_files, seed=cfg.seed, workers=1,
            )
            X.finish_cached_preprocessing(extra_cfg, ctx.maestro)
            X.build_token_store(cache, store, ctx.plan.named, *cfg.aria_token_caps, seed=cfg.seed)
        extra = X.load_token_store(store)
    else:                                                 # loads everything into RAM
        with open(cfg.extra_path, "rb") as f:
            extra = pickle.load(f)
    for p in extra["finetune"]:
        p.style = ctx.plan.style_of(p.composer)
        if not 0 <= p.style < len(ctx.plan.named):
            raise ValueError(f"Unexpected composer in Aria fine-tuning data: {p.composer}")
        p.split = "train"
    ctx.extra_ft = extra["finetune"] if cfg.use_extra_finetune else []
    ctx.pretrain, ctx.pretrain_val = extra["pretrain"], extra["pretrain_val"]
    ctx.pieces = ctx.maestro + ctx.extra_ft
    _data_report(ctx)
    ram("after prepare_v3")
    return ctx


def ram(label: str = ""):
    """Print process and system memory when psutil is available."""
    try:
        import psutil
    except ImportError:
        return
    vm = psutil.virtual_memory()
    print(f"[RAM {label}] process {psutil.Process().memory_info().rss / 2**30:.1f} GB | "
          f"machine in use {(vm.total - vm.available) / 2**30:.1f} of {vm.total / 2**30:.1f} GB")


def _data_report(ctx: CtxV3):
    cfg = ctx.cfg
    rows = []
    for c, name in enumerate(ctx.plan.named):
        m = [p for p in ctx.maestro if p.split == "train" and p.style == c]
        a = [p for p in ctx.extra_ft if p.style == c]
        rows.append({"composer": name,
                     "maestro_tokens_M": round(sum(len(p.ids) for p in m) / 1e6, 2),
                     "aria_tokens_M": round(sum(len(p.ids) for p in a) / 1e6, 2),
                     "maestro_share_%": None, "v3_share_%": round(100 * cfg.named_frac / len(ctx.plan.named), 1)})
    train_all = [p for p in ctx.maestro if p.split == "train" and p.style != -1]
    tot = sum(len(p.ids) for p in train_all)
    for r, c in zip(rows, ctx.named_ids):
        r["maestro_share_%"] = round(100 * sum(len(p.ids) for p in train_all if p.style == c) / tot, 1)
    rows.append({"composer": "OTHER", "maestro_tokens_M": round(sum(len(p.ids) for p in train_all
                                                                     if p.style == len(ctx.plan.named)) / 1e6, 2),
                 "aria_tokens_M": 0.0,
                 "maestro_share_%": round(100 * sum(len(p.ids) for p in train_all if p.style == len(ctx.plan.named)) / tot, 1),
                 "v3_share_%": round(100 * (1 - cfg.named_frac), 1)})
    rows.append({"composer": "pretraining (P)", "maestro_tokens_M": 0.0,
                 "aria_tokens_M": round(sum(len(p.ids) for p in ctx.pretrain) / 1e6, 2),
                 "maestro_share_%": None, "v3_share_%": None})
    df = pd.DataFrame(rows)
    df.to_csv(ctx.out / "data_v3.csv", index=False)
    print(df.to_string(index=False))
    if not ctx.pretrain:
        print("WARNING: no pretraining pieces in extra_pieces.pkl")


def load_classifiers(ctx: CtxV3):
    """Train J and S on MAESTRO only, or load this run's existing checkpoints."""
    maestro = replace(ctx, pieces=ctx.maestro)
    return E.train_judge(maestro), E.train_scorer(maestro)


def build_banks_v3(ctx: CtxV3, judge, scorer) -> Banks:
    """Use Aria in the C/D training reference bank, but not in scoring centroids."""
    cfg = ctx.cfg
    _seed(cfg.seed)
    banks = E.build_banks(replace(ctx, pieces=ctx.maestro), judge, scorer)
    if ctx.extra_ft:
        train_bank = D.StyleBank(ctx.split("train"))
        train_bank.compute_embeddings(judge, device=ctx.device, clip_len=cfg.judge_len)
        banks.train = train_bank
    ram("after build_banks_v3")
    return banks


# =========================================================================== 2. pretraining
def _tcfg(cfg, steps, path, lr, warmup, patience=None) -> TrainConfig:
    return TrainConfig(lr=lr, warmup_steps=min(warmup, steps // 5), max_steps=steps,
                       eval_every=cfg.eval_every, eval_batches=cfg.eval_batches,
                       patience=patience or cfg.patience, ckpt_path=str(path),
                       log_every=max(1, cfg.eval_every // 5))


def pretrain_base(ctx: CtxV3):
    """P: the B/C/D transformer with no style input, trained as a plain language model
    on the Aria pretraining set (validation: held-back Aria files)."""
    cfg, out = ctx.cfg, ctx.out
    path = out / "P.pt"
    if not (path.is_file() and (out / "P_history.json").is_file()):
        assert ctx.pretrain and ctx.pretrain_val, "no pretraining data"
        _seed(cfg.seed + 5)
        m = build_model("D", ctx.vocab.size, pad_id=ctx.vocab.pad, n_styles=ctx.plan.n_styles,
                        context=cfg.chunk_len, **cfg.overrides.get("B", {}))
        print(f"P (pretraining): {count_params(m):,} params, "
              f"{sum(len(p.ids) for p in ctx.pretrain) / 1e6:.0f}M tokens")
        ram("before pretraining")
        tr = D.GeneratorChunks(ctx.pretrain, ctx.vocab, "plain", cfg.batch_size * cfg.eval_every,
                               cfg.chunk_len, augment=True)
        va = D.GeneratorChunks(ctx.pretrain_val, ctx.vocab, "plain",
                               cfg.batch_size * cfg.eval_batches, cfg.chunk_len, fixed=True, seed=1)
        res = train(m, _loader(tr, cfg, True), _loader(va, cfg),
                    _tcfg(cfg, cfg.pretrain_steps, path, cfg.pretrain_lr, cfg.warmup_steps,
                          cfg.pretrain_patience),
                    ctx.device, resume_path=str(out / "P_state.pt"))
        res["params"] = count_params(m)
        _save_json(res, out / "P_history.json")
    else:
        print("P: already pretrained, loading")
    return load_model(path, ctx.device)


def init_from_base(model, base) -> dict:
    """Copies every weight the two models share (token embedding, blocks, final norm,
    output head). Style parameters (B's label table, C's projection) stay freshly
    initialised. Returns {'loaded': n, 'new': [names]}."""
    src = base.state_dict()
    dst = model.state_dict()
    shared = {k: v for k, v in src.items() if k in dst and dst[k].shape == v.shape}
    model.load_state_dict({**dst, **shared})
    new = [k for k in dst if k not in shared]
    if any(not (k.startswith("style_") or k == "null_style") for k in new):
        raise RuntimeError(f"unexpected weights not covered by the base model: {new}")
    return {"loaded": len(shared), "new": new}


# =========================================================================== 3. generators
FROM_BASE = ("B", "C", "D")


def finetune_generator(ctx: CtxV3, name: str, banks: Banks, base=None):
    """B, C, D: start from P, fine-tune at ft_lr. A, B0: from scratch at cfg.lr.
    All use MAESTRO train + Aria named-composer pieces with composer-balanced sampling."""
    cfg, out = ctx.cfg, ctx.out
    path = out / f"{name}.pt"
    if path.is_file() and (out / f"{name}_history.json").is_file():
        print(f"{name}: already trained, skipping")
        return load_model(path, ctx.device)
    _seed(cfg.seed)
    mode = E.GEN_MODES[name]
    arch = name[0]
    over = {"pad_id": ctx.vocab.pad, "n_styles": ctx.plan.n_styles,
            **cfg.overrides.get(arch, {}), **cfg.overrides.get(name, {})}
    if arch != "A":
        over["context"] = cfg.chunk_len
    m = build_model(arch, ctx.vocab.size, **over)
    pretrained = name in FROM_BASE
    if pretrained:
        if base is None:
            raise ValueError(f"{name} starts from the pretrained base: pass base=pretrain_base(ctx)")
        info = init_from_base(m, base)
        print(f"{name} ({mode}): {count_params(m):,} params, {info['loaded']} tensors from P, "
              f"new: {info['new']}")
    else:
        print(f"{name} ({mode}): {count_params(m):,} params, from scratch")

    kw = dict(vocab=ctx.vocab, mode=mode, chunk_len=cfg.chunk_len, bank=banks.train,
              ref_len=cfg.ref_len)
    train_pieces = ctx.split("train")
    sampler = D.StyleBalancedSampler(train_pieces, ctx.named_ids, cfg.named_frac)
    tr = D.GeneratorChunks(train_pieces, n_items=cfg.batch_size * cfg.eval_every, augment=True,
                           sampler=sampler, null_ref_prob=cfg.d_null_prob if mode == "prompt" else 0.0,
                           **kw)
    va = D.GeneratorChunks(ctx.split("validation"), n_items=cfg.batch_size * cfg.eval_batches,
                           fixed=True, seed=1, **kw)
    lr, warm = (cfg.ft_lr, cfg.ft_warmup) if pretrained else (cfg.lr, cfg.warmup_steps)
    res = train(m, _loader(tr, cfg, True), _loader(va, cfg),
                _tcfg(cfg, cfg.ft_steps, path, lr, warm), ctx.device,
                resume_path=str(out / f"{name}_state.pt"))
    res.update(params=count_params(m), pretrained=pretrained)
    _save_json(res, out / f"{name}_history.json")
    return load_model(path, ctx.device)


# =========================================================================== 4. evaluation
def _training_table(ctx: CtxV3, models) -> pd.DataFrame:
    rows = []
    for m in ("P", *models):
        hp = ctx.out / f"{m}_history.json"
        if not hp.exists():
            continue
        h = json.loads(hp.read_text())
        last = h["history"][-1]["val_loss"] if h.get("history") else None
        rows.append({"model": m, "start": "P" if m in FROM_BASE else
                     ("-" if m == "P" else "scratch"),
                     "steps": h.get("steps"), "best_val_loss": round(h["best_val_loss"], 4),
                     "last_val_loss": round(last, 4) if last else None,
                     "early_stopped": h.get("steps", 0) < (ctx.cfg.pretrain_steps if m == "P"
                                                           else ctx.cfg.ft_steps)})
    return pd.DataFrame(rows)


def evaluate_v3(ctx: CtxV3, scorer, banks: Banks, models=("A", "B", "C", "D", "B0")):
    models = tuple(m for m in models if (ctx.out / f"{m}.pt").exists())
    if not models:
        raise FileNotFoundError(f"No generator checkpoints in {ctx.out}")
    pairs = [(a, b) for a, b in V3_PAIRS if a in models and b in models]
    data = pd.read_csv(ctx.out / "data_v3.csv")
    sections = [
        ("v3 setup",
         "B, C, D fine-tuned from P (pretrained on Aria-MIDI, no style labels); A and B0 from "
         "scratch. Validation loss is on MAESTRO validation for generators and on held-back "
         "Aria files for P (not comparable across the two). 'B - B0' isolates pretraining."),
        ("Training data (tokens, millions; share of training chunks)", data),
        ("Training runs", _training_table(ctx, models)),
    ]
    return E.evaluate(ctx, scorer, banks, models, pairs=pairs,
                      curve_models=("A", "B", "C", "D"), clip_free=ctx.cfg.clip_free,
                      title="Results (v3)", extra_sections=sections,
                      ref_guidance=ctx.cfg.d_null_prob > 0)
