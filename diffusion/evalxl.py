"""Evaluation stages for composer-conditioned XL: generation, real references, diffusion classifier.

Stages write JSON / pickles under outputs/overnight/ as they finish, so a crash keeps earlier work.
    gen     sample a rung at labels x w x seeds (DDIM-50, composer-vs-Maestro guidance), MIDI + notes
    real    raw and VAE-reconstructed notes of the fixed real test windows (+ real train windows for PCA)
    dc      diffusion model as classifier on fixed real test windows (shared (t, eps) pairs)
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import upstream, xl
from .common import cfg_path, default_device, load_config, resolve, synchronize
from .dataset import cache_dir_for, load_cache_manifest
from .diffusion import GaussianDiffusion
from .render import postprocess, roll_to_midi, write_midi
from .vae import decode_clip, load_vae

OUT = "outputs/overnight"
SEEDS = list(range(1000, 1064))
WS = (1.0, 2.0, 4.0)
DC_PER_CLASS, DC_PAIRS, DC_SEED = 100, 12, 7
# 11 / 12 = rungs 1 / 2 retrained with learning rates scaled to the embedding (rung "1b" / "2b")
METHOD_OF = {1: "rows", 2: "difffit", 3: "lora", 11: "rows", 12: "difffit"}


# --------------------------------------------------------------------------- notes
def pm_notes(pm) -> np.ndarray:
    ns = [(n.pitch, n.start, n.end, n.velocity) for inst in pm.instruments for n in inst.notes]
    return np.array(sorted(ns, key=lambda r: (r[1], r[0])), dtype=np.float32).reshape(-1, 4)


@torch.no_grad()
def render_notes(z: torch.Tensor, scale: float, vae, cfg, device, midi_dir: Path | None = None,
                 ids: list[str] | None = None, bs: int = 16) -> list[np.ndarray]:
    out = []
    for i in range(0, len(z), bs):
        x = decode_clip(z[i:i + bs].to(device), vae, scale, cfg["vae"]["encode_microbatch"]).cpu()
        rolls = postprocess(x)
        for k in range(len(rolls)):
            pm = roll_to_midi(rolls[k], cfg["data"]["fs"])
            if midi_dir is not None:
                write_midi(pm, midi_dir / f"{ids[i + k]}.mid")
            out.append(pm_notes(pm))
    return out


def window_notes(notes: np.ndarray, t0: float, dur: float = 10.24) -> np.ndarray:
    m = (notes[:, 1] >= t0) & (notes[:, 1] < t0 + dur)
    w = notes[m].copy()
    w[:, 1:3] -= t0
    return w


def perf_notes(path: str) -> np.ndarray:
    return pm_notes(upstream.pretty_midi.PrettyMIDI(path))


# --------------------------------------------------------------------------- features / FD
IOI_EDGES = np.array([0.03, 0.06, 0.12, 0.25, 0.5, 1.0])


def music_features(n: np.ndarray, dur: float = 10.24) -> np.ndarray:
    f = np.zeros(39, dtype=np.float64)
    if len(n) == 0:
        return f
    p, s, v = n[:, 0].astype(int), n[:, 1].astype(np.float64), n[:, 3]
    f[0:12] = np.bincount(p % 12, minlength=12) / len(p)
    f[12:16] = [p.mean() / 88, p.std() / 24, (p < 48).mean(), (p >= 72).mean()]
    f[16] = len(p) / dur / 20
    order = np.lexsort((p, s))
    p, s = p[order], s[order]
    cl = np.concatenate([[0], np.cumsum(np.diff(s) > 0.03)])  # onset clusters within 30 ms
    f[17] = np.bincount(cl).mean() / 5
    if len(p) > 1:
        f[18:31] = np.bincount(np.minimum(np.abs(np.diff(p)), 12), minlength=13) / (len(p) - 1)
    starts = np.array([s[cl == c].min() for c in np.unique(cl)])
    if len(starts) > 1:
        f[31:37] = np.bincount(np.searchsorted(IOI_EDGES[1:], np.diff(starts)), minlength=6)[:6] / (len(starts) - 1)
    f[37:39] = [v.mean() / 127, v.std() / 127]
    return f


def _sqrt_psd(c: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh((c + c.T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    """||mu1-mu2||^2 + tr(C1 + C2 - 2 (C1 C2)^1/2); tr (C1 C2)^1/2 = sum sqrt eig(C1^1/2 C2 C1^1/2)."""
    mu1, mu2 = a.mean(0), b.mean(0)
    c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    s1 = _sqrt_psd(c1)
    tr_covmean = np.sqrt(np.clip(np.linalg.eigvalsh(s1 @ c2 @ s1), 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(c1) + np.trace(c2) - 2 * tr_covmean)


class Projector:
    """Standardise then PCA-k, fitted on real training clips."""

    def __init__(self, ref: np.ndarray, k: int = 16):
        self.mu, self.sd = ref.mean(0), ref.std(0) + 1e-8
        u, s, vt = np.linalg.svd((ref - self.mu) / self.sd, full_matrices=False)
        self.vt = vt[:k]
        self.explained = float((s[:k] ** 2).sum() / (s ** 2).sum())

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mu) / self.sd) @ self.vt.T


# --------------------------------------------------------------------------- models
def load_rung(rung: int, device) -> torch.nn.Module:
    if rung == 0:
        net = xl.composer_model()
    else:
        method = METHOD_OF[rung]
        blob = torch.load(resolve(f"{OUT}/rung{rung}_{method}/checkpoint.pt"), map_location="cpu", weights_only=True)
        net = xl.load_finetuned(method, blob["ema"])
    return net.to(device).eval()


def generate(rung: int, labels: list[int], ws: tuple[float, ...] = WS, seeds: list[int] = SEEDS, bs: int = 8) -> None:
    cfg = load_config()
    dev = default_device()
    net = load_rung(rung, dev)
    vae, _ = load_vae(cfg, dev)
    diffusion = GaussianDiffusion.from_config(cfg, dev)
    root = resolve(f"{OUT}/gen/rung{rung}")
    for w in ws:
        model = xl.GuidedEps(net, w)
        for lab in labels:
            tag = f"{xl.LABEL_NAMES[lab]}_w{w:g}"
            if (root / f"{tag}.pkl").exists():
                continue
            t0 = time.time()
            zs = []
            for i in range(0, len(seeds), bs):
                ch = seeds[i:i + bs]
                y = torch.full((len(ch),), lab, dtype=torch.long)
                zs.append(diffusion.sample(model, "ddim50", GaussianDiffusion.initial_noise(ch), y, ch).float().cpu())
            synchronize(dev)
            z = torch.cat(zs)
            t_samp = time.time() - t0
            ids = [f"r{rung}_{tag}_s{s}" for s in seeds]
            notes = render_notes(z, xl.XL_SCALE, vae, cfg, dev, root / "midi" / tag, ids)
            rec = {"rung": rung, "label": lab, "label_name": xl.LABEL_NAMES[lab], "w": w, "seeds": seeds, "ids": ids,
                   "notes": notes, "n_notes": [len(n) for n in notes], "sampling_seconds": round(t_samp, 1),
                   "latent_std": [round(float(v), 4) for v in z.std(dim=(1, 2, 3))]}
            with open(root / f"{tag}.pkl.tmp", "wb") as f:
                pickle.dump(rec, f)
            (root / f"{tag}.pkl.tmp").replace(root / f"{tag}.pkl")
            print(json.dumps({"set": f"rung{rung}/{tag}", "mean_notes": float(np.mean(rec["n_notes"])),
                              "seconds": round(time.time() - t0, 1)}), flush=True)


def real_reference(n_train: int = 3000, seed: int = 3) -> None:
    """Raw and VAE-reconstructed notes for all named-composer test windows; raw notes for train windows."""
    cfg = load_config()
    dev = default_device()
    cache = cache_dir_for(cfg)
    man = load_cache_manifest(cfg)
    test = pd.read_csv(cache / "test_index.csv")
    test = test[test.composer_id < 3]
    train = pd.read_csv(cache / "train_index.csv")
    train = train[(train.composer_id < 3) & (train.start_frame % 1024 == 0)]
    train = train.sample(n=n_train, random_state=seed)
    perf_paths = {**dict(zip(test.perf_id, test.midi_filename)), **dict(zip(train.perf_id, train.midi_filename))}
    from concurrent.futures import ProcessPoolExecutor
    ids = list(perf_paths)
    with ProcessPoolExecutor(6) as ex:
        allnotes = dict(zip(ids, ex.map(perf_notes, [str(cfg_path(cfg, "maestro_dir") / perf_paths[i]) for i in ids])))
    raw_test = [window_notes(allnotes[p], s / 100) for p, s in zip(test.perf_id, test.start_frame)]
    raw_train = [window_notes(allnotes[p], s / 100) for p, s in zip(train.perf_id, train.start_frame)]
    z_all = np.load(cache / "test_z0.npy", mmap_mode="r")
    rows = test.index.values  # positions in test_index == rows of test_z0.npy
    z = torch.from_numpy(np.ascontiguousarray(z_all[rows]))
    vae, _ = load_vae(cfg, dev)
    t0 = time.time()
    recon = render_notes(z, man["scale"], vae, cfg, dev)
    out = resolve(f"{OUT}/real")
    out.mkdir(parents=True, exist_ok=True)
    rec = {"test_index_rows": rows.tolist(), "test_clip_id": test.clip_id.tolist(), "test_perf_id": test.perf_id.tolist(),
           "test_y": test.composer_id.values.tolist(), "raw_test": raw_test, "recon_test": recon,
           "train_y": train.composer_id.values.tolist(), "raw_train": raw_train, "recon_seconds": round(time.time() - t0, 1)}
    with open(out / "real.pkl", "wb") as f:
        pickle.dump(rec, f)
    print(json.dumps({"test": len(raw_test), "train": len(raw_train), "recon_seconds": rec["recon_seconds"],
                      "raw_notes_mean": float(np.mean([len(n) for n in raw_test])),
                      "recon_notes_mean": float(np.mean([len(n) for n in recon]))}), flush=True)


def dc_windows(per_class: int = DC_PER_CLASS) -> pd.DataFrame:
    cache = cache_dir_for(load_config())
    test = pd.read_csv(cache / "test_index.csv").reset_index().rename(columns={"index": "row"})
    rng = np.random.default_rng(DC_SEED)
    parts = [test[test.composer_id == c].iloc[np.sort(rng.choice((test.composer_id == c).sum(), per_class, replace=False))]
             for c in range(3)]
    return pd.concat(parts).reset_index(drop=True)


@torch.no_grad()
def dc_mse(net, labels: list[int], dev, per_class: int = DC_PER_CLASS, pairs: int = DC_PAIRS, bs: int = 48):
    """eps-MSE of every fixed real test window under every label, shared (t, eps) pairs -> (mse [n, K, L], windows, t)."""
    cfg = load_config()
    k = xl.XL_SCALE / load_cache_manifest(cfg)["scale"]
    win = dc_windows(per_class)
    z_all = np.load(cache_dir_for(cfg) / "test_z0.npy", mmap_mode="r")
    z0 = torch.from_numpy(np.ascontiguousarray(z_all[win.row.values])) * k
    n, K = len(win), pairs
    g = torch.Generator().manual_seed(DC_SEED)
    t = (torch.arange(K).repeat(n, 1) * (1000 // K) + torch.randint(0, 1000 // K, (n, K), generator=g)).clamp(max=999)
    eps = torch.randn(n, K, 4, 128, 16, generator=g)
    diffusion = GaussianDiffusion.from_config(cfg, dev)
    flat_z = z0.repeat_interleave(K, 0)
    flat_t, flat_e = t.reshape(-1), eps.reshape(-1, 4, 128, 16)
    mse = torch.zeros(n * K, len(labels))
    for i in range(0, n * K, bs):
        sl = slice(i, i + bs)
        zt = diffusion.q_sample(flat_z[sl].to(dev), flat_t[sl].to(dev), flat_e[sl].to(dev))
        for j, lab in enumerate(labels):
            y = torch.full((zt.shape[0],), lab, dtype=torch.long, device=dev)
            mse[sl, j] = (net(zt, flat_t[sl].to(dev), y) - flat_e[sl].to(dev)).pow(2).mean(dim=(1, 2, 3)).cpu()
    return mse.reshape(n, K, len(labels)).numpy(), win, t


@torch.no_grad()
def diffusion_classifier(rung: int, labels: list[int], name: str, bs: int = 48) -> None:
    dev = default_device()
    net = load_rung(rung, dev)
    t0 = time.time()
    mse, win, t = dc_mse(net, labels, dev, bs=bs)
    out = resolve(f"{OUT}/dc")
    out.mkdir(parents=True, exist_ok=True)
    rec = {"rung": rung, "labels": labels, "label_names": [xl.LABEL_NAMES[l] for l in labels], "t": t.numpy(),
           "clip_id": win.clip_id.tolist(), "perf_id": win.perf_id.tolist(), "y": win.composer_id.values,
           "mse": mse, "seconds": round(time.time() - t0, 1)}
    with open(out / f"{name}.pkl", "wb") as f:
        pickle.dump(rec, f)
    pred = np.array(labels)[mse.mean(1).argmin(1)]
    print(json.dumps({"dc": name, "seconds": rec["seconds"],
                      "pred_counts": {xl.LABEL_NAMES[l]: int((pred == l).sum()) for l in labels}}), flush=True)


def random_samples(n: int = 4) -> None:
    """Pre-registered (not hand-picked) listening set: the first n seeds of every generated set, MIDI + WAV."""
    import shutil
    from .render import midi_to_wav
    cfg = load_config()
    root = resolve(f"{OUT}/random_samples")
    rows = []
    for p in sorted(resolve(f"{OUT}/gen").glob("rung*/*.pkl")):
        r = pickle.load(open(p, "rb"))
        tag = f"{r['label_name']}_w{r['w']:g}"
        for sid, seed, nn in list(zip(r["ids"], r["seeds"], r["n_notes"]))[:n]:
            src = p.parent / "midi" / tag / f"{sid}.mid"
            dst = root / f"rung{r['rung']}" / f"{sid}.mid"
            if not dst.with_suffix(".wav").exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, dst)
                midi_to_wav(dst, dst.with_suffix(".wav"), cfg_path(cfg, "soundfont"), cfg["render"]["sample_rate"],
                            cfg["render"]["gain"], 10.24)
            rows.append({"rung": r["rung"], "label": r["label_name"], "w": r["w"], "seed": seed, "notes": nn,
                         "midi": str(dst.relative_to(root)), "wav": str(dst.with_suffix(".wav").relative_to(root))})
    (root / "index.json").write_text(json.dumps({"rule": f"first {n} pre-registered seeds of every set", "samples": rows},
                                                indent=1))
    print(json.dumps({"samples": len(rows)}), flush=True)


def regression_check() -> None:
    """New code path (7-row table, GuidedEps w=1) must reproduce the recorded rung-0 notes for seeds 0-7."""
    expected = [193, 157, 106, 115, 28, 73, 23, 100]  # NOTES.md, Huang XL DDIM-50, Maestro, scale 1.2465
    cfg = load_config()
    dev = default_device()
    net = load_rung(0, dev)
    vae, _ = load_vae(cfg, dev)
    diffusion = GaussianDiffusion.from_config(cfg, dev)
    seeds = list(range(8))
    z = diffusion.sample(xl.GuidedEps(net, 1.0), "ddim50", GaussianDiffusion.initial_noise(seeds),
                         torch.zeros(8, dtype=torch.long), seeds).float().cpu()
    got = [len(n) for n in render_notes(z, xl.XL_SCALE, vae, cfg, dev)]
    res = {"expected": expected, "got": got, "match": got == expected}
    out = resolve(f"{OUT}/regression_check.json")
    out.write_text(json.dumps(res))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gen", "real", "dc", "regress", "samples"])
    ap.add_argument("--rung", type=int, default=0)
    ap.add_argument("--labels", default="")
    ap.add_argument("--ws", default="1,2,4")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    labs = [int(x) for x in a.labels.split(",") if x]
    if a.stage == "gen":
        generate(a.rung, labs, tuple(float(x) for x in a.ws.split(",")))
    elif a.stage == "real":
        real_reference()
    elif a.stage == "regress":
        regression_check()
    elif a.stage == "samples":
        random_samples()
    else:
        diffusion_classifier(a.rung, labs, a.name)
