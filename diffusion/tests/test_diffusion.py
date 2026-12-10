"""Diffusion math: schedule, q_sample, DDPM-1000 and DDIM-50 against float64 references."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from diffusion.diffusion import GaussianDiffusion


class ToyEps(torch.nn.Module):
    """Deterministic stand-in noise predictor that records the timesteps it is called with."""

    num_classes = 4

    def __init__(self):
        super().__init__()
        self.seen: list[int] = []

    def forward(self, z, t, y):
        self.seen.append(int(t[0]))
        return 0.3 * torch.tanh(z) + 1e-4 * t.view(-1, 1, 1, 1).float() + 0.01 * y.view(-1, 1, 1, 1).float()


def toy_np(z, i, y):
    return 0.3 * np.tanh(z) + 1e-4 * i + 0.01 * y


@pytest.fixture(scope="module")
def d():
    return GaussianDiffusion()


def test_schedule_endpoints(d):
    b = d.np["betas"]
    assert len(b) == 1000 and b[0] == pytest.approx(1e-4) and b[-1] == pytest.approx(0.02)
    assert np.allclose(np.diff(b), (0.02 - 1e-4) / 999)
    ab = np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))
    assert np.allclose(d.np["alpha_bar"], ab, rtol=0, atol=1e-15)
    assert d.np["alpha_bar_prev"][0] == 1.0
    pv = d.np["posterior_variance"]
    assert (pv >= 0).all() and pv[0] == 0.0 and np.all(pv[1:] <= b[1:])


def test_q_sample_closed_form_and_broadcasting(d):
    g = torch.Generator().manual_seed(0)
    z0, eps = torch.randn(3, 4, 128, 16, generator=g), torch.randn(3, 4, 128, 16, generator=g)
    i = torch.tensor([0, 499, 999])
    zt = d.q_sample(z0, i, eps).double().numpy()
    ab = d.np["alpha_bar"][i.numpy()].reshape(-1, 1, 1, 1)
    ref = np.sqrt(ab) * z0.double().numpy() + np.sqrt(1 - ab) * eps.double().numpy()
    assert np.allclose(zt, ref, atol=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_q_sample_on_mps(d):
    dm = GaussianDiffusion(device="mps")
    z0, eps, i = torch.randn(2, 4, 128, 16), torch.randn(2, 4, 128, 16), torch.tensor([5, 900])
    a = d.q_sample(z0, i, eps)
    b = dm.q_sample(z0.to("mps"), i.to("mps"), eps.to("mps")).cpu()
    assert torch.allclose(a, b, atol=1e-5)


def test_ddim_indices_mapping_and_update(d):
    assert d.ddim_indices == list(range(980, -1, -20))
    m = ToyEps()
    x_T = GaussianDiffusion.initial_noise([7, 8])
    y = torch.tensor([1, 3])
    out = d.ddim_sample(m, x_T, y).double().numpy()
    assert m.seen == list(range(980, -1, -20))  # model receives original indices
    ab = d.np["alpha_bar"]
    z, yn = x_T.double().numpy(), y.numpy().reshape(-1, 1, 1, 1)
    seq = list(range(980, -1, -20)) + [-1]
    for i, j in zip(seq[:-1], seq[1:]):
        e = toy_np(z, i, yn)
        z0 = (z - np.sqrt(1 - ab[i]) * e) / np.sqrt(ab[i])
        A = ab[j] if j >= 0 else 1.0  # virtual clean index
        z = np.sqrt(A) * z0 + np.sqrt(1 - A) * e
    assert np.allclose(out, z, rtol=1e-4, atol=1e-4)


def test_ddim_deterministic_and_batch_independent(d):
    m = ToyEps()
    y = torch.tensor([0, 2])
    a = d.ddim_sample(m, GaussianDiffusion.initial_noise([3, 5]), y)
    b = d.ddim_sample(m, GaussianDiffusion.initial_noise([3, 5]), y)
    c = d.ddim_sample(m, GaussianDiffusion.initial_noise([5]), y[1:])
    assert torch.equal(a, b) and torch.allclose(a[1:], c, atol=1e-6)


def test_ddpm_steps_noise_and_final_mean(d):
    m = ToyEps()
    seeds = [11, 12]
    x_T, y = GaussianDiffusion.initial_noise(seeds), torch.tensor([0, 1])
    out = d.ddpm_sample(m, x_T, y, seeds)
    assert m.seen == list(range(999, -1, -1)) and torch.isfinite(out).all()
    again = d.ddpm_sample(ToyEps(), x_T, y, seeds)
    single = d.ddpm_sample(ToyEps(), x_T[1:], y[1:], seeds[1:])
    assert torch.equal(out, again) and torch.allclose(out[1:], single, atol=1e-5)
    # float64 reference with the same per-sample noise streams
    ab, al, be, pv = (d.np[k] for k in ("alpha_bar", "alphas", "betas", "posterior_variance"))
    gens = GaussianDiffusion.step_noise_generators(seeds)
    z, yn = x_T.double().numpy(), y.numpy().reshape(-1, 1, 1, 1)
    for i in range(999, -1, -1):
        e = toy_np(z, i, yn)
        mu = (z - be[i] * e / np.sqrt(1 - ab[i])) / np.sqrt(al[i])
        if i > 0:
            n = torch.stack([torch.randn((4, 128, 16), generator=g) for g in gens]).double().numpy()
            z = mu + np.sqrt(pv[i]) * n
        else:
            z = mu  # no noise at the last step
    assert np.allclose(out.double().numpy(), z, atol=1e-3)


def test_sampler_dispatch_and_labels(d):
    x_T = GaussianDiffusion.initial_noise([1])
    with pytest.raises(ValueError):
        d.sample(ToyEps(), "ddim25", x_T, torch.tensor([0]), [1])
    with pytest.raises(ValueError):
        d.sample(ToyEps(), "ddim50", x_T, torch.tensor([4]), [1])
    assert GaussianDiffusion.sampler_steps("ddim50") == 50 and GaussianDiffusion.sampler_steps("ddpm1000") == 1000
