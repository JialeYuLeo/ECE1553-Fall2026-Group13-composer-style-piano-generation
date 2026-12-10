"""Latent cache: segment-sharing equivalence, training-only scale, layout/metadata, sampler."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import torch

from diffusion.common import cfg_path, read_json
from diffusion.dataset import (LatentSplit, NaturalSampler, cache_identity, encode_performance, fit_scale,
                               load_cache_manifest)
from diffusion.preprocess import load_manifests, maestro_path, midi_to_roll, normalize, to_uint8
from diffusion.vae import encode_clip


def _first_test_perf(cfg):
    perfs, _, _ = load_manifests(cfg)
    p = perfs[perfs.split == "test"].sort_values("perf_id").iloc[0]
    roll = to_uint8(midi_to_roll(maestro_path(cfg, p.midi_filename), cfg["data"]["fs"]))
    return p, roll


def test_segment_sharing_equals_encode_clip(cfg, maestro_ready, vae_cpu):
    vae, _ = vae_cpu
    p, roll = _first_test_perf(cfg)
    starts = [0, 512, 1024]  # overlapping windows at the train stride share segments
    u = encode_performance(roll, starts, vae, torch.device("cpu"), microbatch=16)
    x = torch.stack([torch.from_numpy(normalize(roll[:, :, s : s + 1024])) for s in starts])
    ref = encode_clip(x, vae)
    assert u.shape == (3, 4, 128, 16) and u.dtype == torch.float32
    assert torch.allclose(u, ref, atol=1e-5)
    assert torch.equal(u[0, :, 64:], u[1, :, :64])  # shared segments are literally the same latents


def test_fit_scale_is_population_std(tmp_path):
    g = torch.Generator().manual_seed(0)
    parts = [torch.randn(n, 4, 128, 16, generator=g) * 0.8 + 0.1 for n in (3, 1, 5)]
    for k, u in enumerate(parts):
        torch.save({"perf_id": k, "start_frames": list(range(len(u))), "u": u}, tmp_path / f"{k}.pt")
    torch.save({"perf_id": 9, "start_frames": [], "u": torch.zeros(0, 4, 128, 16)}, tmp_path / "9.pt")
    info = fit_scale(tmp_path, [0, 1, 2, 9])
    allv = torch.cat(parts).double().numpy().ravel()
    assert info["train_std"] == pytest.approx(allv.std(ddof=0), rel=1e-12)
    assert info["scale"] == pytest.approx(1 / allv.std(ddof=0), rel=1e-12)
    assert info["train_coordinates"] == allv.size


def test_cache_identity_changes_with_inputs(cfg, maestro_ready):
    a = cache_identity(cfg)
    c2 = copy.deepcopy(cfg)
    c2["data"]["preprocessing_version"] = "something-else"
    assert cache_identity(c2)["cache_id"] != a["cache_id"]
    with pytest.raises(FileNotFoundError):
        load_cache_manifest(c2)  # a changed representation never reuses an old cache


def test_cache_contract(cfg, latent_cache):
    cache_dir, m = latent_cache
    assert m["scale"] == pytest.approx(1 / m["train_std"]) and m["scale"] > 0
    assert m["identity"]["upstream_sha"] and m["identity"]["vae_ckpt_sha256"] == cfg["assets"]["vae_ckpt"]["sha256"]
    audit = {r["split"]: r for r in read_json(cfg_path(cfg, "data_dir") / "audit.json")["per_split"]}
    for split in ("train", "validation", "test"):
        idx = pd.read_csv(cache_dir / f"{split}_index.csv")
        arr = np.load(cache_dir / f"{split}_z0.npy", mmap_mode="r")
        assert arr.dtype == np.float32 and arr.shape == (len(idx), 4, 128, 16)
        assert list(idx.columns) == ["clip_id", "perf_id", "midi_filename", "composer_id", "split", "start_frame"]
        assert (idx.split == split).all() and idx.clip_id.is_unique and idx.composer_id.between(0, 3).all()
        assert m["counts"][split]["clips"] == len(idx) == audit[split]["usable_windows"]
    tr = np.load(cache_dir / "train_z0.npy", mmap_mode="r")
    sub = np.asarray(tr[:: max(1, len(tr) // 2000)], dtype=np.float64)
    assert abs(sub.std() - 1.0) < 0.05  # scaled training latents have ~unit std


def test_cached_rows_match_fresh_encoding(cfg, latent_cache, vae_cpu):
    """B>1 ordering: rows of the cache correspond to their index entries."""
    cache_dir, m = latent_cache
    vae, _ = vae_cpu
    idx = pd.read_csv(cache_dir / "validation_index.csv")
    arr = np.load(cache_dir / "validation_z0.npy", mmap_mode="r")
    picks = [0, len(idx) // 2, len(idx) - 1]
    xs = []
    for k in picks:
        r = idx.iloc[k]
        roll = to_uint8(midi_to_roll(maestro_path(cfg, r.midi_filename), cfg["data"]["fs"]))
        xs.append(torch.from_numpy(normalize(roll[:, :, r.start_frame : r.start_frame + 1024])))
    fresh = encode_clip(torch.stack(xs), vae) * m["scale"]
    cached = torch.from_numpy(np.stack([arr[k] for k in picks]))
    assert torch.allclose(fresh, cached, atol=2e-3)  # cache encoded on MPS, reference on CPU


def test_latent_split_and_natural_sampler(cfg, latent_cache):
    cache_dir, _ = latent_cache
    s = LatentSplit(cache_dir, "validation", mmap=True)
    z, y = s.batch(torch.tensor([3, 1, 2]))
    assert z.shape == (3, 4, 128, 16) and z.dtype == torch.float32 and y.dtype == torch.long
    assert torch.equal(y, s.y[[3, 1, 2]])


def test_natural_sampler_epochs_and_resume():
    it = iter(NaturalSampler(10, 3, seed=5))
    first = [next(it) for _ in range(3)]  # 9 of 10 indices, ragged tail dropped
    assert len(torch.cat(first).unique()) == 9
    s = NaturalSampler(10, 3, seed=5)
    it = iter(s)
    for _ in range(4):
        next(it)
    resumed = iter(NaturalSampler(10, 3, **s.state()))
    assert all(torch.equal(next(it), next(resumed)) for _ in range(5))


def test_sampling_render_path_on_real_latent(cfg, latent_cache, vae_cpu, tmp_path):
    """sample.py's decode (saved scale) -> MIDI -> WAV path, on a real cached test latent."""
    from diffusion.sample import render_latents

    cache_dir, m = latent_cache
    vae, _ = vae_cpu
    z = torch.from_numpy(np.array(np.load(cache_dir / "test_z0.npy", mmap_mode="r")[100:101]))
    row = render_latents(z, m["scale"], vae, cfg, tmp_path, ["real"], wav=True, device=torch.device("cpu"))[0]
    assert row["notes"] > 0 and row["wav_non_silent"] and abs(row["latent_std"] - 1) < 0.5
