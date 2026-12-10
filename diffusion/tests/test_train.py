"""Training mechanics on the real latent cache (CPU, a few steps): gradients, EMA, checkpoints,
bit-exact resume, generation through a real checkpoint, MPS smoke benchmark."""
from __future__ import annotations

import copy
import json

import pytest
import torch

from diffusion.dataset import LatentSplit
from diffusion.diffusion import GaussianDiffusion
from diffusion.dit import build_model
from diffusion.train import (assert_no_hidden_fallback, benchmark, ema_update, load_checkpoint, make_ema,
                             make_optimizer, overfit_check, train, train_step)


@pytest.fixture(scope="module")
def tiny(cfg, latent_cache):
    cache_dir, manifest = latent_cache
    c = copy.deepcopy(cfg)
    c["train"].update(device="cpu", batch_size=4, log_every=2, val_every=4, ckpt_every=2,
                      val_max_windows=16, val_batch_size=8)
    tr = LatentSplit(cache_dir, "train", mmap=True)
    va = LatentSplit(cache_dir, "validation", mmap=True)
    return c, tr, va, manifest


def _run(tiny, run_dir, **kw):
    c, tr, va, m = tiny
    return train(c, train_split=tr, val_split=va, manifest=kw.pop("manifest", m), run_dir=run_dir, quiet=True, **kw)


def test_ema_initialization_and_update(cfg):
    torch.manual_seed(0)
    model = build_model(cfg)
    ema = make_ema(model)
    assert not ema.training and not any(p.requires_grad for p in ema.parameters())
    assert all(e.data_ptr() != p.data_ptr() for e, p in zip(ema.parameters(), model.parameters()))
    opt = make_optimizer(model, cfg)
    assert {id(p) for g in opt.param_groups for p in g["params"]} == {id(p) for p in model.parameters()}
    before = [e.clone() for e in ema.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.5)
    ema_update(ema, model, 0.999)
    for b, e, p in zip(before, ema.parameters(), model.parameters()):
        assert torch.allclose(e, 0.999 * b + 0.001 * p, atol=1e-7)


def test_train_step_gradients(cfg, tiny, vae_cpu):
    vae, _ = vae_cpu
    assert not any(p.requires_grad for p in vae.parameters())
    c, tr, _, _ = tiny
    torch.manual_seed(0)
    model = build_model(c)
    ema, opt = make_ema(model), make_optimizer(model, c)
    d = GaussianDiffusion.from_config(c, "cpu")
    z0, y = tr.batch(torch.arange(4))
    init = {n: p.detach().clone() for n, p in model.named_parameters()}
    losses = [float(train_step(model, ema, opt, d, z0, y, c)) for _ in range(3)]
    assert all(torch.isfinite(torch.tensor(losses)))
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.net.y_embedder.embedding_table.weight.grad.abs().sum() > 0  # conditioning learns by step 3
    assert any(not torch.equal(p, init[n]) for n, p in model.named_parameters())


def test_tiny_overfit_loss_decreases(tiny):
    c, *_ = tiny
    out = overfit_check(c, steps=40, batch_size=4, device_name="cpu", write=False)
    assert out["final_loss"] < out["initial_loss"] and out["grad_norms"][0]["all_finite"]


def test_checkpoint_contents_and_bitexact_resume(tiny, tmp_path):
    full = _run(tiny, tmp_path / "full", max_steps=6)
    _run(tiny, tmp_path / "part", max_steps=4)
    with pytest.raises(RuntimeError):
        _run(tiny, tmp_path / "part", max_steps=6)  # never silently restarts over an existing run
    _run(tiny, tmp_path / "part", max_steps=6, resume="latest")
    a = load_checkpoint(tmp_path / "full/checkpoints/latest.pt")
    b = load_checkpoint(tmp_path / "part/checkpoints/latest.pt")
    m = tiny[3]
    assert a["step"] == b["step"] == full["step"] == 6
    for k in ("model", "ema", "optimizer", "config", "sampler", "composer_map", "latent_scale", "provenance", "rng",
              "ema_decay", "best_val_mse"):
        assert k in a
    assert a["latent_scale"] == m["scale"] and a["composer_map"] == m["composer_map"]
    assert a["provenance"]["cache_id"] == m["cache_id"] and a["ema_decay"] == 0.999
    assert any(not torch.equal(a["model"][k], a["ema"][k]) for k in a["model"])  # EMA is a separate average
    for part in ("model", "ema"):
        assert all(torch.equal(a[part][k], b[part][k]) for k in a[part]), part
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    assert all(torch.equal(sa[i]["exp_avg"], sb[i]["exp_avg"]) for i in sa)
    assert a["sampler"] == b["sampler"]
    rows = [json.loads(x) for x in (tmp_path / "part/metrics.jsonl").read_text().splitlines()]
    tr_rows = [r for r in rows if r["kind"] == "train"]
    assert [r["step"] for r in tr_rows] == [2, 4, 6] and all("lr" in r and "elapsed_s" in r for r in tr_rows)
    assert any(r["kind"] == "val" and "ema_val_mse" in r for r in rows)
    assert (tmp_path / "part/metrics.csv").exists() and (tmp_path / "full/checkpoints/best.pt").exists()
    # a crash after logging past the checkpoint: resuming drops those rows instead of duplicating them
    with open(tmp_path / "part/metrics.jsonl", "a") as f:
        f.write(json.dumps({"step": 99, "kind": "train", "train_mse": 1.0}) + "\n")
    from diffusion.train import MetricsLog
    assert MetricsLog(tmp_path / "part").truncate_after(6) == 1
    bad = dict(m, scale=m["scale"] * 2)
    with pytest.raises(RuntimeError):
        _run(tiny, tmp_path / "part", max_steps=8, resume="latest", manifest=bad)


def test_generation_through_checkpoint(tiny, tmp_path):
    from diffusion.sample import generate
    from diffusion.upstream import pretty_midi

    c = tiny[0]
    _run(tiny, tmp_path / "run", max_steps=2)
    ck = str(tmp_path / "run/checkpoints/latest.pt")
    out = tmp_path / "samples"
    rows = generate(c, composer=1, seeds=[0, 1], sampler="ddim50", checkpoint=ck, out_dir=str(out), wav=True,
                    device_name="cpu")
    again = generate(c, composer=1, seeds=[1], sampler="ddim50", checkpoint=ck, out_dir=str(out), wav=False,
                     device_name="cpu")
    assert again[0]["latent_mean"] == rows[1]["latent_mean"] and again[0]["latent_std"] == rows[1]["latent_std"]
    ddpm = generate(c, composer=3, seeds=[5], sampler="ddpm1000", checkpoint=ck, out_dir=str(out), wav=False,
                    device_name="cpu")
    assert ddpm[0]["steps"] == 1000
    lines = [json.loads(x) for x in (out / "samples.jsonl").read_text().splitlines()]
    assert len(lines) == 3 and len({r["sample_id"] for r in lines}) == 3
    need = {"sample_id", "composer_id", "composer_name", "seed", "sampler", "steps", "checkpoint", "midi", "wav"}
    assert all(need <= set(r) for r in lines)
    r0 = rows[0]
    assert r0["composer_name"] == "Ludwig van Beethoven" and r0["steps"] == 50
    pretty_midi.PrettyMIDI(str(out / r0["midi"]))  # valid MIDI
    assert (out / r0["wav"]).stat().st_size > 44 and r0["wav_seconds"] >= 10.24
    assert (out / "export_info.json").exists()


def test_progress_snapshots_do_not_change_training(tiny, tmp_path):
    c, tr, va, m = tiny
    c2 = copy.deepcopy(c)
    c2["train"].update(sample_at_steps=[2], sample_seeds=[0])
    _run(tiny, tmp_path / "plain", max_steps=4)
    train(c2, train_split=tr, val_split=va, manifest=m, run_dir=tmp_path / "snap", max_steps=4, quiet=True)
    a = load_checkpoint(tmp_path / "plain/checkpoints/latest.pt")
    b = load_checkpoint(tmp_path / "snap/checkpoints/latest.pt")
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])  # RNG isolated from sampling
    assert all(torch.equal(a["ema"][k], b["ema"][k]) for k in a["ema"])
    snap = tmp_path / "snap/samples/step_0000002"
    rows = [json.loads(x) for x in (snap / "samples.jsonl").read_text().splitlines()]
    assert sorted(r["composer_id"] for r in rows) == [0, 1, 2, 3] and all(r["sampler"] == "ddim50" for r in rows)
    assert all((snap / r["midi"]).exists() and (snap / r["wav"]).exists() for r in rows)
    assert rows[0]["checkpoint"] == "step_0000002.pt" and (tmp_path / "snap/checkpoints/step_0000002.pt").exists()
    logged = [json.loads(x) for x in (tmp_path / "snap/metrics.jsonl").read_text().splitlines()]
    assert any(r["kind"] == "samples" and r["samples"] == 4 for r in logged)


def test_hidden_mps_fallback_is_refused(monkeypatch):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    with pytest.raises(RuntimeError):
        assert_no_hidden_fallback(torch.device("mps"))
    assert_no_hidden_fallback(torch.device("cpu"))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_mps_smoke_benchmark(cfg, latent_cache):
    out = benchmark(cfg, warmup=3, steps=5, device_name="mps", write=False)
    assert out["parameter_devices"] == ["mps"] and out["measured_steps"] == 5
    assert out["median_step_ms"] > 0 and out["final_loss"] == out["final_loss"]
