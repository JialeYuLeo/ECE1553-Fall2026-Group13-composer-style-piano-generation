"""Scaled latent cache, dataset and loader (spec §3 "Encode and cache", §7).

Cache layout (``cache/latents/<cache_id>/``):
  shards/<perf_id>.pt     unscaled latents of one performance's usable windows (resumable stage)
  <split>_z0.npy          float32 [N, 4, 128, 16], z0 = s * u (s fitted on train only)
  <split>_index.csv       clip_id, perf_id, midi_filename, composer_id, split, start_frame
  manifest.json           composer map, scale, provenance, counts

Windows are built from VAE-encoded 128-frame segments. Train/eval strides (512/1024) are
multiples of 128, so overlapping windows share whole segments: each segment is encoded once
per performance and windows are assembled from them. This is the same computation as
``encode_clip`` per window (the VAE encodes segments independently; GroupNorm is per sample);
``tests/test_dataset.py`` checks equality on real windows.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from . import upstream
from .common import cfg_path, get_device, read_json, sha256_file, write_json
from .preprocess import SPLITS, load_manifests, maestro_path, midi_to_roll, to_uint8
from .vae import encode_segments, load_vae

CACHE_FORMAT = 1
SEG = 128
NSEG = 8


# --------------------------------------------------------------------------- identity
def cache_identity(cfg: dict[str, Any]) -> dict[str, Any]:
    d = cfg["data"]
    data_dir = cfg_path(cfg, "data_dir")
    ident = {
        "cache_format": CACHE_FORMAT,
        "preprocessing_version": d["preprocessing_version"],
        "fs": d["fs"], "window_frames": d["window_frames"], "segment_frames": d["segment_frames"],
        "train_stride": d["train_stride"], "eval_stride": d["eval_stride"],
        "upstream_sha": upstream.UPSTREAM_SHA,
        "vae_ckpt_sha256": cfg["assets"]["vae_ckpt"]["sha256"],
        "maestro_metadata_sha256": sha256_file(cfg_path(cfg, "maestro_dir") / "maestro-v3.0.0.csv"),
        "window_manifest_sha256": sha256_file(data_dir / "windows.csv.gz"),
        "composer_map_sha256": sha256_file(data_dir / "composer_map.json"),
        "seed": cfg["seed"],
    }
    ident["cache_id"] = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]
    return ident


def cache_dir_for(cfg: dict[str, Any]) -> Path:
    return cfg_path(cfg, "latent_dir") / cache_identity(cfg)["cache_id"]


def load_cache_manifest(cfg: dict[str, Any]) -> dict[str, Any]:
    d = cache_dir_for(cfg)
    path = d / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"no complete latent cache for the current inputs at {d} (run `cli cache`)")
    m = read_json(path)
    if m["identity"] != cache_identity(cfg):
        raise RuntimeError("latent cache is stale: inputs changed since it was built; rebuild with `cli cache`")
    return m


# --------------------------------------------------------------------------- stage 1: shards
def _roll_job(path: str, fs: int) -> np.ndarray:
    return to_uint8(midi_to_roll(path, fs))


def _bounded_map(ex: ProcessPoolExecutor, fn, args: list[tuple], depth: int) -> Iterator:
    """Ordered ``ex.map`` that keeps at most ``depth`` results in flight (bounded RAM)."""
    from collections import deque

    pending: deque = deque()
    it = iter(args)
    for a in it:
        pending.append(ex.submit(fn, *a))
        if len(pending) >= depth:
            break
    while pending:
        yield pending.popleft().result()
        nxt = next(it, None)
        if nxt is not None:
            pending.append(ex.submit(fn, *nxt))


def _assemble(u_seg: torch.Tensor, seg_index: dict[int, int], starts: list[int]) -> torch.Tensor:
    """[n_seg,4,16,16] segment latents -> [n_win,4,128,16] window latents (time, pitch)."""
    rows = [[seg_index[s // SEG + k] for k in range(NSEG)] for s in starts]
    idx = torch.tensor(rows, dtype=torch.long)  # [n_win, 8]
    g = u_seg[idx]  # [n_win, 8, 4, 16, 16]  (pitch, time) per segment
    g = g.permute(0, 2, 3, 1, 4).reshape(len(starts), 4, 16, NSEG * 16)  # concat segments on time
    return g.transpose(-1, -2).contiguous()  # [n_win, 4, 128, 16]


@torch.no_grad()
def encode_performance(roll_u8: np.ndarray, starts: list[int], vae, device, microbatch: int) -> torch.Tensor:
    seg_ids = sorted({s // SEG + k for s in starts for k in range(NSEG)})
    seg_index = {j: n for n, j in enumerate(seg_ids)}
    roll = torch.from_numpy(roll_u8)
    segs = torch.stack([roll[:, :, j * SEG : (j + 1) * SEG] for j in seg_ids])  # [n,3,128,128] uint8
    out = []
    for i in range(0, len(segs), microbatch):
        x = segs[i : i + microbatch].to(device).float() / 63.5 - 1.0  # upstream normalization
        out.append(encode_segments(x, vae, microbatch).cpu())
    return _assemble(torch.cat(out), seg_index, starts)


def selected_performances(cfg, splits, limit_perfs: int | None) -> pd.DataFrame:
    perfs, _, _ = load_manifests(cfg)
    perfs = perfs[perfs.split.isin(splits)].sort_values("perf_id")
    if limit_perfs:
        perfs = perfs.groupby("split", group_keys=False).head(limit_perfs)
    return perfs


def build_shards(cfg, cache_dir: Path, perfs: pd.DataFrame) -> dict[str, Any]:
    _, windows, _ = load_manifests(cfg)
    usable = windows[~windows.background]
    shard_dir = cache_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    todo = [p for p in perfs.itertuples() if not (shard_dir / f"{p.perf_id}.pt").exists()]
    stats = {"performances": len(perfs), "already_cached": len(perfs) - len(todo)}
    if not todo:
        return stats
    device = get_device(cfg["vae"]["device"])
    vae, _ = load_vae(cfg, device)
    mb = cfg["vae"]["encode_microbatch"]
    starts_of = usable.groupby("perf_id").start_frame.apply(list).to_dict()
    jobs = [(str(maestro_path(cfg, p.midi_filename)), cfg["data"]["fs"]) for p in todo]
    t0, n_seg = time.time(), 0
    workers = cfg["data"]["num_workers"]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rolls = _bounded_map(ex, _roll_job, jobs, depth=2 * workers)
        for p, roll_u8 in tqdm(zip(todo, rolls), total=len(todo), desc="encode"):
            starts = [int(s) for s in starts_of.get(p.perf_id, [])]
            if starts:
                u = encode_performance(roll_u8, starts, vae, device, mb)
                n_seg += len({s // SEG + k for s in starts for k in range(NSEG)})
            else:
                u = torch.zeros(0, 4, 128, 16)
            if not torch.isfinite(u).all():
                raise RuntimeError(f"non-finite latents for perf {p.perf_id} ({p.midi_filename})")
            tmp = shard_dir / f"{p.perf_id}.pt.tmp"
            torch.save({"perf_id": int(p.perf_id), "start_frames": starts, "u": u}, tmp)
            tmp.replace(shard_dir / f"{p.perf_id}.pt")
    elapsed = time.time() - t0
    stats.update({"encoded_now": len(todo), "segments_encoded": n_seg, "seconds": round(elapsed, 1),
                  "segments_per_second": round(n_seg / max(elapsed, 1e-9), 1)})
    return stats


# --------------------------------------------------------------------------- stage 2: scale
def fit_scale(shard_dir: Path, train_perf_ids: list[int]) -> dict[str, Any]:
    """Population std of all training latent coordinates (float64, Chan's parallel merge)."""
    n, mean, m2 = 0, 0.0, 0.0
    for pid in train_perf_ids:
        u = torch.load(shard_dir / f"{pid}.pt", weights_only=True)["u"].double()
        if u.numel() == 0:
            continue
        nb = u.numel()
        mb = float(u.mean())
        m2b = float(((u - mb) ** 2).sum())
        delta = mb - mean
        tot = n + nb
        mean += delta * nb / tot
        m2 += m2b + delta * delta * n * nb / tot
        n = tot
    var = m2 / n
    std = var ** 0.5
    if not np.isfinite(std) or std <= 0:
        raise RuntimeError(f"invalid training latent std {std}")
    return {"scale": 1.0 / std, "train_std": std, "train_mean": mean, "train_coordinates": n}


# --------------------------------------------------------------------------- stage 3: finalize
def finalize(cfg, cache_dir: Path, ident: dict[str, Any], scale_info: dict[str, Any],
             perfs: pd.DataFrame) -> dict[str, Any]:
    _, _, cmap = load_manifests(cfg)
    shard_dir = cache_dir / "shards"
    s = scale_info["scale"]
    counts = {}
    for split in [sp for sp in SPLITS if sp in set(perfs.split)]:
        ps = perfs[perfs.split == split].sort_values("perf_id")
        rows, total = [], 0
        for p in ps.itertuples():
            blob = torch.load(shard_dir / f"{p.perf_id}.pt", weights_only=True)
            total += len(blob["start_frames"])
        z = np.lib.format.open_memmap(cache_dir / f"{split}_z0.npy.tmp", mode="w+", dtype=np.float32,
                                      shape=(total, 4, 128, 16))
        k = 0
        for p in ps.itertuples():
            blob = torch.load(shard_dir / f"{p.perf_id}.pt", weights_only=True)
            n = len(blob["start_frames"])
            if n:
                z[k : k + n] = (blob["u"] * s).numpy().astype(np.float32)
            for st in blob["start_frames"]:
                rows.append({"clip_id": f"{split}-{p.perf_id:04d}-{st:07d}", "perf_id": p.perf_id,
                             "midi_filename": p.midi_filename, "composer_id": int(p.composer_id),
                             "split": split, "start_frame": int(st)})
            k += n
        z.flush()
        del z
        Path(cache_dir / f"{split}_z0.npy.tmp").replace(cache_dir / f"{split}_z0.npy")
        pd.DataFrame(rows).to_csv(cache_dir / f"{split}_index.csv", index=False)
        counts[split] = {"clips": total, "per_class": pd.DataFrame(rows).composer_id.value_counts().sort_index().to_dict() if rows else {}}
    manifest = {
        "identity": ident, "cache_id": ident["cache_id"],
        "composer_map": {"classes": cmap["classes"], "other_id": cmap["other_id"]},
        **scale_info, "counts": counts, "dtype": "float32", "layout": "[N, 4 channels, 128 time, 16 pitch]",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": str(torch.__version__), "python": platform.python_version(),
        "encode_device": cfg["vae"]["device"],
    }
    write_json(cache_dir / "manifest.json", manifest)
    return manifest


def build_cache(cfg: dict[str, Any], splits: list[str] | None = None, limit_perfs: int | None = None,
                keep_shards: bool = True) -> dict[str, Any]:
    """Resumable: re-running skips performances whose shard already exists.

    ``splits`` restricts encoding (e.g. to finish train first); the cache is finalized only
    once every split has all its shards. ``limit_perfs`` builds a small debug cache in a
    separate directory (never used by training).
    """
    ident = cache_identity(cfg)
    if limit_perfs:
        cache_dir = cfg_path(cfg, "latent_dir") / f"limited_{ident['cache_id']}_{limit_perfs}"
    else:
        cache_dir = cache_dir_for(cfg)
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_json(cache_dir / "identity.json", ident)
    stats = build_shards(cfg, cache_dir, selected_performances(cfg, list(splits or SPLITS), limit_perfs))
    perfs = selected_performances(cfg, list(SPLITS), limit_perfs)
    missing = [pid for pid in perfs.perf_id if not (cache_dir / "shards" / f"{pid}.pt").exists()]
    if missing:
        print(f"{len(missing)} performances not cached yet; re-run `cli cache` to finish, then it finalizes")
        return {"identity": ident, "cache_id": ident["cache_id"], "scale": None,
                "counts": {"missing_performances": len(missing)}, "build_stats": stats}
    scale_info = fit_scale(cache_dir / "shards", list(perfs[perfs.split == "train"].perf_id))
    manifest = finalize(cfg, cache_dir, ident, scale_info, perfs)
    manifest["build_stats"] = stats
    manifest["limited_to_perfs_per_split"] = limit_perfs
    write_json(cache_dir / "manifest.json", manifest)
    if not keep_shards and not limit_perfs:
        for f in (cache_dir / "shards").glob("*.pt"):
            f.unlink()
    return manifest


# --------------------------------------------------------------------------- dataset / loader
class LatentSplit:
    """An in-memory split of the cache: z0 float32 [N,4,128,16] and composer labels [N]."""

    def __init__(self, cache_dir: Path, split: str, mmap: bool = False):
        self.index = pd.read_csv(cache_dir / f"{split}_index.csv")
        arr = np.load(cache_dir / f"{split}_z0.npy", mmap_mode="r" if mmap else None)
        self.z0 = torch.from_numpy(np.ascontiguousarray(arr)) if not mmap else arr
        self.y = torch.tensor(self.index.composer_id.values, dtype=torch.long)
        if len(self.y) != len(self.z0):
            raise RuntimeError(f"{split}: index/array length mismatch")

    def __len__(self) -> int:
        return len(self.y)

    def batch(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.z0[idx] if isinstance(self.z0, torch.Tensor) else torch.from_numpy(self.z0[idx.numpy()])
        return z, self.y[idx]


class NaturalSampler:
    """Uniform shuffling without class reweighting; resumable by (epoch, position)."""

    def __init__(self, n: int, batch_size: int, seed: int, epoch: int = 0, position: int = 0):
        self.n, self.bs, self.seed, self.epoch, self.pos = n, batch_size, seed, epoch, position
        self._perm = self._make_perm()

    def _make_perm(self) -> torch.Tensor:
        return torch.randperm(self.n, generator=torch.Generator().manual_seed(self.seed + self.epoch))

    def state(self) -> dict[str, int]:
        return {"epoch": self.epoch, "position": self.pos, "seed": self.seed}

    def __iter__(self) -> Iterator[torch.Tensor]:
        while True:
            if self.pos + self.bs > self.n:  # drop the ragged tail, start a new epoch
                self.epoch, self.pos = self.epoch + 1, 0
                self._perm = self._make_perm()
            idx = self._perm[self.pos : self.pos + self.bs]
            self.pos += self.bs
            yield idx
