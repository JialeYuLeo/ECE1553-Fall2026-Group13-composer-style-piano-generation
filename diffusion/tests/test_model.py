"""MusicDiT-Small (upstream DiTRotary): shapes, parameter count, zero init, patch order, attention paths."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from diffusion import upstream
from diffusion.dit import build_model, raw_patchify, raw_unpatchify, set_fused_attention, trainable_parameters

EXPECTED_PARAMS = 7_447_584  # measured on the upstream DiTRotary with the spec's Small arguments


def randomize(model: nn.Module, seed: int = 0, std: float = 0.02) -> nn.Module:
    """Seeded non-zero weights so tests are not trivially satisfied by the zero-initialized output."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * std)
    return model


@pytest.fixture(scope="module")
def model(cfg):
    torch.manual_seed(0)
    return build_model(cfg).eval()


def test_parameter_count_and_architecture(model, cfg):
    assert trainable_parameters(model) == EXPECTED_PARAMS
    net = model.net
    assert type(net).__name__ == "DiTRotary" and len(net.blocks) == 6
    assert net.out_channels == 4 and net.y_embedder.embedding_table.num_embeddings == 4  # no CFG null row
    assert all(b.attn.fused_attn for b in net.blocks)


def test_output_shape_finite_and_zero_init(model):
    z = torch.randn(3, 4, 128, 16)
    out = model(z, torch.tensor([0, 500, 999]), torch.tensor([0, 1, 3]))
    assert out.shape == (3, 4, 128, 16) and torch.isfinite(out).all()
    assert torch.count_nonzero(out) == 0  # AdaLN-Zero final layer
    assert torch.count_nonzero(model.net.final_layer.linear.weight) == 0


def test_label_and_input_validation(model):
    z, t = torch.randn(2, 4, 128, 16), torch.tensor([1, 2])
    with pytest.raises(ValueError):
        model(z, t, None)
    with pytest.raises(ValueError):
        model(z, t, torch.tensor([0, 4]))
    with pytest.raises(ValueError):
        model(z, torch.tensor([0, 1000]), torch.tensor([0, 1]))
    with pytest.raises(ValueError):
        model(torch.randn(2, 4, 16, 128), t, torch.tensor([0, 1]))  # pitch/time swapped layout


def test_raw_patch_inverse_matches_upstream_order(model):
    z = torch.randn(2, 4, 128, 16)  # non-symmetric, B > 1
    p = raw_patchify(z)
    assert p.shape == (2, 256, 32) and torch.equal(raw_unpatchify(p), z)
    # token k = time k//2, pitch group k%2; within a token pitch-major, channel innermost
    assert torch.equal(p[1, 2 * 37 + 1, 4 * 3 + 2], z[1, 2, 37, 8 + 3])
    emb = upstream.dit_module().FlattenPatchify1D(4, (128, 16), 256, 8)
    emb.MLP = nn.Identity()
    assert torch.equal(emb(z), p)  # Huang's patch ordering
    assert torch.equal(model.net.unpatchify(p), z)  # Huang's inverse


def test_conditioning_changes_output(cfg):
    m = randomize(build_model(cfg)).eval()
    z, t = torch.randn(1, 4, 128, 16), torch.tensor([300])
    with torch.no_grad():
        outs = [m(z, t, torch.tensor([c])) for c in range(4)]
        out_t = m(z, torch.tensor([700]), torch.tensor([0]))
    assert all(not torch.allclose(outs[0], o) for o in outs[1:])
    assert not torch.allclose(outs[0], out_t)


def test_sdpa_matches_explicit_attention(cfg):
    m = randomize(build_model(cfg), seed=1).eval()
    z, t, y = torch.randn(2, 4, 128, 16), torch.tensor([10, 900]), torch.tensor([2, 3])
    with torch.no_grad():
        set_fused_attention(m, True)
        a = m(z, t, y)
        set_fused_attention(m, False)
        b = m(z, t, y)
    set_fused_attention(m, True)
    assert a.abs().max() > 0 and torch.allclose(a, b, atol=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_mps_matches_cpu(cfg):
    m = randomize(build_model(cfg), seed=2).eval()
    z, t, y = torch.randn(2, 4, 128, 16), torch.tensor([10, 900]), torch.tensor([0, 1])
    with torch.no_grad():
        a = m(z, t, y)
        b = m.to("mps")(z.to("mps"), t.to("mps"), y.to("mps")).cpu()
    assert torch.allclose(a, b, atol=1e-4)
