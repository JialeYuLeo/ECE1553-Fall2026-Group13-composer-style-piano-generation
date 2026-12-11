"""Composer judge: 3-way (Schubert / Beethoven / Chopin) CNN on binary onset rasters, real clips only.

Input: 88 keys (MIDI 21-108) x 256 frames of 40 ms = 10.24 s, 1 where a note starts. Built from
note lists, so real clips (MAESTRO MIDI notes) and generated clips (notes of our exported MIDI)
go through the same function. No velocity, pedal or duration (performance and decoder cues).

Splits: judge-train = official train performances minus held-out compositions (grouped by catalog
number); judge-val = official validation + held-out train compositions; test = official test
windows of cache ``test_index.csv``. Model selection uses validation only.
"""
from __future__ import annotations

import json
import pickle
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from . import upstream
from .common import cfg_path, default_device, load_config, resolve
from .dataset import cache_dir_for
from .preprocess import load_metadata

FPS, FRAMES, LOW, KEYS = 25, 256, 21, 88
CLASSES = ["Schubert", "Beethoven", "Chopin"]  # = cache composer ids 0, 1, 2
OUT = "outputs/overnight/judge"


# --------------------------------------------------------------------------- rasters
def onset_raster(pitch: np.ndarray, start: np.ndarray, t0: float = 0.0, frames: int = FRAMES) -> np.ndarray:
    r = np.zeros((KEYS, frames), dtype=np.uint8)
    f = np.floor((np.asarray(start, dtype=np.float64) - t0) * FPS + 1e-6).astype(np.int64)
    p = np.asarray(pitch, dtype=np.int64) - LOW
    ok = (f >= 0) & (f < frames) & (p >= 0) & (p < KEYS)
    r[p[ok], f[ok]] = 1
    return r


def notes_pitch_start(pm) -> tuple[np.ndarray, np.ndarray]:
    ns = [(n.pitch, n.start) for inst in pm.instruments for n in inst.notes]
    if not ns:
        return np.zeros(0, np.int64), np.zeros(0)
    a = np.array(ns)
    return a[:, 0].astype(np.int64), a[:, 1].astype(np.float64)


def _perf_raster(path: str) -> np.ndarray:
    pm = upstream.pretty_midi.PrettyMIDI(path)
    p, s = notes_pitch_start(pm)
    frames = int(np.ceil(pm.get_end_time() * FPS)) + FRAMES
    return onset_raster(p, s, 0.0, frames)


# --------------------------------------------------------------------------- splits
_CAT = {"Franz Schubert": [("D", r"\bD\.?\s*(\d+)")],
        "Ludwig van Beethoven": [("WoO", r"\bWoO\.?\s*(\d+)"), ("Op", r"\bOp\.?\s*(\d+)")],
        "Frédéric Chopin": [("Op", r"\bOp\.?\s*(\d+)")]}


def composition_key(composer: str, title: str) -> str:
    for tag, pat in _CAT.get(composer, []):
        m = re.search(pat, title, flags=re.I)
        if m:
            return f"{composer}|{tag}{m.group(1)}"
    return f"{composer}|{re.sub(r'[^a-z0-9]+', ' ', title.lower()).strip()}"


def build_data(cfg=None, holdout_frac: float = 0.15, seed: int = 0, workers: int = 6) -> dict:
    cfg = cfg or load_config()
    cache = cache_dir_for(cfg)
    meta = load_metadata(cfg_path(cfg, "maestro_dir")).set_index("midi_filename")
    idx = {s: pd.read_csv(cache / f"{s}_index.csv") for s in ("train", "validation", "test")}
    idx = {s: d[d.composer_id < 3].copy() for s, d in idx.items()}
    perfs = pd.concat([d.groupby("perf_id").agg(midi_filename=("midi_filename", "first"),
                                                composer_id=("composer_id", "first"), split=("split", "first"),
                                                n_windows=("clip_id", "size")) for d in idx.values()]).reset_index()
    perfs["title"] = perfs.midi_filename.map(meta.canonical_title)
    perfs["composer"] = perfs.midi_filename.map(meta.canonical_composer)
    perfs["key"] = [composition_key(c, t) for c, t in zip(perfs.composer, perfs.title)]
    # hold out ~holdout_frac of each composer's train windows, whole compositions at a time
    rng = np.random.default_rng(seed)
    perfs["judge_split"] = perfs.split.map({"train": "train", "validation": "val", "test": "test"})
    for c in range(3):
        tr = perfs[(perfs.split == "train") & (perfs.composer_id == c)]
        keys = tr.groupby("key").n_windows.sum()
        order = rng.permutation(keys.index.values)
        held, total = [], keys.sum()
        for k in order:
            if keys[held].sum() >= holdout_frac * total:
                break
            if keys[k] > 0.3 * holdout_frac * total * 3:  # skip a single huge composition (e.g. D960 groups)
                continue
            held.append(k)
        perfs.loc[(perfs.split == "train") & perfs.key.isin(held), "judge_split"] = "val"
    test_keys = set(perfs[perfs.split == "test"].key)
    leak = perfs[(perfs.judge_split != "test") & perfs.key.isin(test_keys)]
    # never change the test set; instead keep test compositions out of judge train/val
    perfs.loc[leak.index, "judge_split"] = "excluded"
    paths = [str(cfg_path(cfg, "maestro_dir") / f) for f in perfs.midi_filename]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        rasters = list(ex.map(_perf_raster, paths, chunksize=4))
    raster = dict(zip(perfs.perf_id, rasters))
    # evaluation windows (eval stride 1024 frames at 100 Hz = 256 raster frames)
    win = []
    for s, d in idx.items():
        dd = d if s != "train" else d[d.start_frame % 1024 == 0]
        win.append(dd[["clip_id", "perf_id", "composer_id", "start_frame"]].assign(src=s))
    win = pd.concat(win)
    win["judge_split"] = win.perf_id.map(perfs.set_index("perf_id").judge_split)
    win = win[win.judge_split.isin(["val", "test"])].reset_index(drop=True)
    return {"perfs": perfs, "raster": raster, "windows": win, "parse_seconds": round(time.time() - t0, 1),
            "leak_keys_into_test": sorted(set(leak.key)),
            "excluded_performances": leak.groupby("composer_id").size().to_dict(),
            "excluded_titles": sorted(set(leak.title))}


def window_raster(data: dict, perf_id: int, start_frame: int) -> np.ndarray:
    s = start_frame // 4
    return data["raster"][perf_id][:, s:s + FRAMES]


# --------------------------------------------------------------------------- model
class JudgeCNN(nn.Module):
    def __init__(self, width: int = 32, emb: int = 128, n_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        w = width
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 4 * w))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(4 * w * (KEYS // 16) * 2, emb), nn.ReLU())
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(emb, n_classes))

    def embed(self, x):  # x [B,1,88,256] float
        h = self.features(x)                                  # [B,4w,5,16]
        h = F.adaptive_avg_pool2d(h, (KEYS // 16, 2))          # keep register, pool time
        return self.head(h)

    def forward(self, x):
        return self.out(self.embed(x))


def metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 3) -> dict:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    rec = [cm[c, c] / max(cm[c].sum(), 1) for c in range(n_classes)]
    return {"n": int(len(y_true)), "accuracy": float((y_true == y_pred).mean()) if len(y_true) else float("nan"),
            "balanced_accuracy": float(np.mean(rec)), "recall": {CLASSES[c]: float(rec[c]) for c in range(n_classes)},
            "confusion": cm.tolist()}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


@torch.no_grad()
def predict(model: JudgeCNN, rasters: np.ndarray, device, bs: int = 256) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, embs = [], []
    for i in range(0, len(rasters), bs):
        x = torch.from_numpy(rasters[i:i + bs]).float().unsqueeze(1).to(device)
        e = model.embed(x)
        probs.append(F.softmax(model.out(e), -1).cpu())
        embs.append(e.cpu())
    return torch.cat(probs).numpy(), torch.cat(embs).numpy()


def eval_rasters(data: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    w = data["windows"][data["windows"].judge_split == split]
    x = np.stack([window_raster(data, p, s) for p, s in zip(w.perf_id, w.start_frame)])
    return x, w.composer_id.values.astype(int)


def train(data: dict, device, steps: int = 3000, bs: int = 128, lr: float = 1e-3, width: int = 32,
          pitch_shift: int = 2, seed: int = 0, eval_every: int = 250, min_onsets: int = 8) -> tuple[JudgeCNN, dict]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perfs = data["perfs"]
    tr = {c: perfs[(perfs.judge_split == "train") & (perfs.composer_id == c)].perf_id.values for c in range(3)}
    xv, yv = eval_rasters(data, "val")
    model = JudgeCNN(width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    best, hist = (-1.0, None, 0), []
    for step in range(1, steps + 1):
        model.train()
        xb, yb = np.zeros((bs, KEYS, FRAMES), np.uint8), np.zeros(bs, np.int64)
        for i in range(bs):
            c = int(rng.integers(3))
            while True:
                r = data["raster"][int(rng.choice(tr[c]))]
                o = int(rng.integers(0, max(1, r.shape[1] - FRAMES)))
                win = r[:, o:o + FRAMES]
                if win.shape[1] == FRAMES and win.sum() >= min_onsets:
                    break
            if pitch_shift:
                k = int(rng.integers(-pitch_shift, pitch_shift + 1))
                win = np.roll(win, k, axis=0)
                if k > 0:
                    win[:k] = 0
                elif k < 0:
                    win[k:] = 0
            xb[i], yb[i] = win, c
        x = torch.from_numpy(xb).float().unsqueeze(1).to(device)
        loss = F.cross_entropy(model(x), torch.from_numpy(yb).to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == steps:
            p, _ = predict(model, xv, device)
            m = metrics(yv, p.argmax(1))
            hist.append({"step": step, "loss": round(float(loss.detach()), 4), "val_bal_acc": round(m["balanced_accuracy"], 4),
                         "val_recall": {k: round(v, 3) for k, v in m["recall"].items()}})
            if m["balanced_accuracy"] > best[0]:
                best = (m["balanced_accuracy"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, step)
    model.load_state_dict(best[1])
    return model.eval(), {"best_val_bal_acc": best[0], "best_step": best[2], "history": hist,
                          "config": {"steps": steps, "bs": bs, "lr": lr, "width": width, "pitch_shift": pitch_shift,
                                     "seed": seed, "min_onsets": min_onsets}}


def load_data(path: str | Path | None = None) -> dict:
    with open(resolve(path or f"{OUT}/data.pkl"), "rb") as f:
        return pickle.load(f)


def save_judge(model: JudgeCNN, info: dict, path: str | Path) -> None:
    torch.save({"state": model.state_dict(), "info": info}, resolve(path))


def load_judge(path: str | Path, device) -> JudgeCNN:
    blob = torch.load(resolve(path), map_location="cpu", weights_only=False)
    m = JudgeCNN(blob["info"]["config"]["width"])
    m.load_state_dict(blob["state"])
    return m.to(device).eval()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train"])
    ap.add_argument("--name", default="A")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--pitch-shift", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = resolve(OUT)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "build":
        d = build_data()
        with open(out / "data.pkl", "wb") as f:
            pickle.dump(d, f, protocol=4)
        w = d["windows"]
        summary = {"parse_seconds": d["parse_seconds"],
                   "performances": d["perfs"].groupby(["judge_split", "composer_id"]).size().unstack().to_dict(),
                   "eval_windows": w.groupby(["judge_split", "composer_id"]).size().unstack().to_dict(),
                   "leak_keys_into_test": d["leak_keys_into_test"],
                   "excluded_performances": d["excluded_performances"], "excluded_titles": d["excluded_titles"]}
        (out / "data_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        print(json.dumps(summary, indent=2, default=str))
    else:
        d = load_data()
        dev = default_device()
        t0 = time.time()
        model, info = train(d, dev, steps=a.steps, width=a.width, pitch_shift=a.pitch_shift, lr=a.lr, seed=a.seed)
        info["train_seconds"] = round(time.time() - t0, 1)
        save_judge(model, info, out / f"judge_{a.name}.pt")
        (out / f"train_{a.name}.json").write_text(json.dumps(info, indent=2))
        print(json.dumps({k: v for k, v in info.items() if k != "history"}, indent=2))
        print(json.dumps(info["history"][-4:], indent=1))
