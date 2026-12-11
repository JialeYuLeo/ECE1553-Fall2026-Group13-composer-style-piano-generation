"""Simple evaluation of one fine-tuned run (used by the Colab notebook; works on MPS too).

Two results:
1. Diffusion classifier: does the model itself tell Schubert / Beethoven / Chopin apart on 300
   real test clips? (balanced accuracy; chance = 0.33)
2. Judge on generated clips: for each composer and guidance w, how often the judge (trained on
   real clips only, 61% on real test clips) names the requested composer, compared with the same
   model's Maestro clips from the same seeds ("gain" > 0 = the label moved the music the right way).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import xl
from .common import load_config, resolve, synchronize
from .diffusion import GaussianDiffusion
from .evalxl import dc_mse, render_notes
from .judge import CLASSES, load_judge, metrics, predict
from .report_xl import rasters_of
from .vae import load_vae

JUDGE = "results/judge_A.pt"


def load_run(run_dir: str | Path, device) -> torch.nn.Module:
    blob = torch.load(resolve(run_dir) / "checkpoint.pt", map_location="cpu", weights_only=True)
    net = xl.load_finetuned(blob["method"], blob["ema"], rank=blob["info"].get("rank", 8))
    return net.to(device).eval()


def dc_eval(net, device, per_class: int = 100, pairs: int = 12) -> dict:
    labels = [*xl.COMPOSER_LABELS, xl.MAESTRO]
    mse, win, _ = dc_mse(net, labels, device, per_class, pairs)
    m = mse.mean(1)  # [n, 4]
    y = win.composer_id.values
    res = metrics(y, m[:, :3].argmin(1))
    res["own_minus_maestro_mse"] = float((m[np.arange(len(y)), y] - m[:, 3]).mean())  # < 0: own label fits better
    return res


@torch.no_grad()
def gen_eval(net, device, ws=(1.0, 4.0, 8.0), n: int = 64, bs: int = 32, midi_dir: Path | None = None) -> pd.DataFrame:
    cfg = load_config()
    vae, _ = load_vae(cfg, device)
    diffusion = GaussianDiffusion.from_config(cfg, device)
    judge = load_judge(JUDGE, device)
    seeds = list(range(1000, 1000 + n))
    rows, base = [], None
    for lab, w in [(xl.MAESTRO, 1.0)] + [(lab, float(w)) for w in ws for lab in xl.COMPOSER_LABELS]:
        model = xl.GuidedEps(net, w)
        zs = []
        for i in range(0, n, bs):
            ch = seeds[i:i + bs]
            y = torch.full((len(ch),), lab, dtype=torch.long)
            zs.append(diffusion.sample(model, "ddim50", GaussianDiffusion.initial_noise(ch), y, ch).float().cpu())
        synchronize(device)
        tag = f"{xl.LABEL_NAMES[lab]}_w{w:g}"
        notes = render_notes(torch.cat(zs), xl.XL_SCALE, vae, cfg, device,
                             midi_dir / tag if midi_dir else None, [f"{tag}_s{s}" for s in seeds])
        pred = predict(judge, rasters_of(notes), device)[0].argmax(1)
        mix = {c: float((pred == i).mean()) for i, c in enumerate(CLASSES)}
        row = {"label": xl.LABEL_NAMES[lab], "w": w, "notes_per_clip": round(float(np.mean([len(x) for x in notes])), 1),
               **{f"judge_says_{c}": round(v, 3) for c, v in mix.items()}}
        if lab == xl.MAESTRO:
            base = mix
        else:
            name = xl.LABEL_NAMES[lab]
            row.update(judge_acc=round(mix[name], 3), maestro_baseline=round(base[name], 3),
                       gain=round(mix[name] - base[name], 3))
        rows.append(row)
        print(row, flush=True)
    return pd.DataFrame(rows)


def evaluate(run_dir: str | Path, ws=(1.0, 4.0, 8.0), n: int = 64, dc_per_class: int = 100, dc_pairs: int = 12,
             bs: int = 32, device=None) -> dict:
    """Evaluate a run's EMA weights; writes eval.json, gen_table.csv and midi/ into the run folder."""
    from .common import default_device
    device = device or default_device()
    run = resolve(run_dir)
    net = load_run(run, device)
    dc = dc_eval(net, device, dc_per_class, dc_pairs)
    print({"diffusion_classifier_balanced_acc": round(dc["balanced_accuracy"], 3), "recall": dc["recall"],
           "own_minus_maestro_mse": dc["own_minus_maestro_mse"]}, flush=True)
    table = gen_eval(net, device, ws, n, bs, run / "midi")
    table.to_csv(run / "gen_table.csv", index=False)
    comp = table[table.label != "Maestro"]
    res = {"run": str(run_dir), "diffusion_classifier": dc,
           "judge_mean_acc_by_w": comp.groupby("w").judge_acc.mean().round(3).to_dict(),
           "judge_mean_gain_by_w": comp.groupby("w").gain.mean().round(3).to_dict(),
           "gen_table": table.to_dict(orient="records")}
    (run / "eval.json").write_text(json.dumps(res, indent=2, default=float))
    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def render_wavs(run_dir: str | Path, per_set: int = 2) -> list[Path]:
    """Render the first `per_set` MIDI files of every generated set to WAV (needs FluidSynth)."""
    from .common import cfg_path
    from .render import midi_to_wav
    cfg = load_config()
    out = []
    for d in sorted((resolve(run_dir) / "midi").iterdir()):
        for mid in sorted(d.glob("*.mid"))[:per_set]:
            wav = resolve(run_dir) / "wav" / f"{mid.stem}.wav"
            midi_to_wav(mid, wav, cfg_path(cfg, "soundfont"), cfg["render"]["sample_rate"], cfg["render"]["gain"], 10.24)
            out.append(wav)
    return out
