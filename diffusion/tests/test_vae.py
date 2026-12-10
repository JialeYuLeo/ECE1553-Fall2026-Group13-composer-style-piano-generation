"""Frozen VAE: checkpoint load, shapes, ordering, upstream parity (real checkpoint, CPU)."""
from __future__ import annotations

import pytest
import torch

from diffusion import upstream
from diffusion.vae import decode_clip, encode_clip


def real_like_batch(B=3, seed=0):
    """Sparse, non-symmetric normalized rolls in the representation's value set."""
    g = torch.Generator().manual_seed(seed)
    x = torch.full((B, 3, 128, 1024), -1.0)
    for b in range(B):
        for _ in range(60):
            p = int(torch.randint(30, 100, (1,), generator=g))
            s = int(torch.randint(0, 1000, (1,), generator=g))
            d = int(torch.randint(5, 60, (1,), generator=g))
            v = float(torch.randint(30, 120, (1,), generator=g))
            x[b, 0, p, s : s + d] = v / 63.5 - 1
            x[b, 1, p, s] = 1.0
        x[b, 2, 21:109, 100 + 200 * b] = 120 / 63.5 - 1
    return x


def test_checkpoint_keys_and_frozen(vae_cpu):
    vae, rep = vae_cpu
    assert rep["missing_keys"] == []
    assert rep["unexpected_key_prefixes"] == ["loss.logvar", "loss.perceptual_loss"]
    assert rep["load_mode"].startswith("weights_only=True")
    assert not vae.training and all(not p.requires_grad for p in vae.parameters())
    assert isinstance(vae.loss, torch.nn.Identity)


def test_encode_decode_shapes_and_ordering(vae_cpu):
    vae, _ = vae_cpu
    x = real_like_batch(3)
    u = encode_clip(x, vae, microbatch=5)  # microbatch not dividing 8B on purpose
    assert u.shape == (3, 4, 128, 16) and u.dtype == torch.float32 and torch.isfinite(u).all()
    singles = torch.cat([encode_clip(x[i : i + 1], vae) for i in range(3)])
    assert torch.allclose(u, singles, atol=1e-5)
    # segment k of clip b lives at latent time rows 16k..16k+15
    seg = vae.encode(x[1:2, :, :, 256:384], range_fix=False).mode()  # (1,4,16,16), pitch x time
    assert torch.allclose(u[1, :, 32:48, :], seg[0].transpose(-1, -2), atol=1e-5)
    xr = decode_clip(u * 1.7, vae, saved_scale=1.7, microbatch=7)
    assert xr.shape == (3, 3, 128, 1024)
    xr_single = decode_clip((u * 1.7)[2:3], vae, 1.7)
    assert torch.allclose(xr[2:3], xr_single, atol=1e-5)
    assert ((xr - x) ** 2).mean() < 0.02


def test_encode_is_deterministic_mode(vae_cpu):
    vae, _ = vae_cpu
    x = real_like_batch(1, seed=3)
    assert torch.equal(encode_clip(x, vae), encode_clip(x, vae))


def test_parity_with_upstream_get_kl_input_and_decode(vae_cpu):
    vae, _ = vae_cpu
    x = real_like_batch(2, seed=1)
    u = encode_clip(x, vae)
    up = upstream.get_kl_input(torch.device("cpu"))(x, microbatch=-1, model=vae, scale_factor=1.25, recombine=False)
    assert torch.allclose(u * 1.25, up, atol=1e-6)
    from diffusion.render import postprocess

    dec_up = upstream.midi_util_functions()["decode_sample_for_midi"](u * 1.25, embed_model=vae, scale_factor=1.25)
    ours = postprocess(decode_clip(u * 1.25, vae, 1.25))
    assert (ours != dec_up.numpy().transpose(0, 3, 1, 2)).sum() == 0


def test_rejects_wrong_layout(vae_cpu):
    vae, _ = vae_cpu
    with pytest.raises(ValueError):
        encode_clip(torch.zeros(1, 3, 1024, 128), vae)
    with pytest.raises(ValueError):
        decode_clip(torch.zeros(1, 4, 16, 128), vae, 1.0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_mps_matches_cpu(cfg, vae_cpu):
    from diffusion.vae import load_vae

    vae_mps, _ = load_vae(cfg, torch.device("mps"))
    x = real_like_batch(2, seed=2)
    u_cpu = encode_clip(x, vae_cpu[0])
    u_mps = encode_clip(x.to("mps"), vae_mps).cpu()
    assert torch.allclose(u_cpu, u_mps, atol=1e-3)
