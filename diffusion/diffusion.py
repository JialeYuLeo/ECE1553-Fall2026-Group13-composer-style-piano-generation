"""Gaussian diffusion: linear schedule, q_sample, noise-MSE loss, DDPM-1000 and DDIM-50 (spec §6).

Index conventions: mathematical t = 1..T, code index i = t - 1 = 0..T-1. ``alpha_bar[i]`` is the
code-indexed cumulative product; the clean state (mathematical t = 0) has alpha_bar = 1 and is
represented in DDIM by the virtual index -1. The model always receives original code indices.

Random draws (initial noise, DDPM fresh noise) come from seeded CPU generators and are moved to
the model device, so a given seed gives the same noise on CPU and MPS.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from . import upstream
from .dit import check_labels


class GaussianDiffusion:
    def __init__(self, num_timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02,
                 device: torch.device | str = "cpu", ddim_spacing: str = "ddim50"):
        T = num_timesteps
        betas = np.linspace(beta_start, beta_end, T, dtype=np.float64)  # upstream "linear" schedule (T=1000)
        alphas = 1.0 - betas
        alpha_bar = np.cumprod(alphas)
        alpha_bar_prev = np.append(1.0, alpha_bar[:-1])
        posterior_variance = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
        self.T = T
        self.device = torch.device(device)
        self.np = {"betas": betas, "alphas": alphas, "alpha_bar": alpha_bar, "alpha_bar_prev": alpha_bar_prev,
                   "posterior_variance": posterior_variance}
        f32 = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device)  # noqa: E731
        self.betas = f32(betas)
        self.alphas = f32(alphas)
        self.alpha_bar = f32(alpha_bar)
        self.sqrt_alpha_bar = f32(np.sqrt(alpha_bar))
        self.sqrt_one_minus_alpha_bar = f32(np.sqrt(1.0 - alpha_bar))
        self.posterior_variance = f32(posterior_variance)
        self.ddim_spacing = ddim_spacing
        self.ddim_indices = sorted(upstream.space_timesteps()(T, ddim_spacing), reverse=True)  # 980..0

    @classmethod
    def from_config(cls, cfg, device) -> "GaussianDiffusion":
        d = cfg["diffusion"]
        return cls(d["num_timesteps"], d["beta_start"], d["beta_end"], device, d["ddim_spacing"])

    # ------------------------------------------------------------------ training
    @staticmethod
    def _gather(v: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        return v[i].view(-1, 1, 1, 1)

    def q_sample(self, z0: torch.Tensor, i: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        return self._gather(self.sqrt_alpha_bar, i) * z0 + self._gather(self.sqrt_one_minus_alpha_bar, i) * eps

    def training_loss(self, model, z0: torch.Tensor, y: torch.Tensor, i: torch.Tensor | None = None,
                      eps: torch.Tensor | None = None) -> torch.Tensor:
        if i is None:
            i = torch.randint(0, self.T, (z0.shape[0],), device=z0.device)
        if eps is None:
            eps = torch.randn_like(z0)
        return F.mse_loss(model(self.q_sample(z0, i, eps), i, y), eps)

    def predict_z0(self, zt: torch.Tensor, i: int, eps_hat: torch.Tensor) -> torch.Tensor:
        return (zt - self.sqrt_one_minus_alpha_bar[i] * eps_hat) / self.sqrt_alpha_bar[i]

    # ------------------------------------------------------------------ sampling
    @staticmethod
    def initial_noise(seeds: list[int], shape=(4, 128, 16)) -> torch.Tensor:
        """One CPU-seeded Gaussian draw per sample (independent of batch composition)."""
        return torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(int(s))) for s in seeds])

    def _prep(self, model, x_T: torch.Tensor, y: torch.Tensor):
        num_classes = getattr(model, "num_classes", None)
        if num_classes is not None:
            check_labels(y.cpu(), num_classes)
        return x_T.to(self.device), y.to(self.device)

    @staticmethod
    def step_noise_generators(seeds: list[int]) -> list[torch.Generator]:
        """Per-sample generators for DDPM fresh noise, a stream separate from the initial noise."""
        return [torch.Generator().manual_seed(int(s) + 2**32) for s in seeds]

    @torch.no_grad()
    def ddpm_sample(self, model, x_T: torch.Tensor, y: torch.Tensor, seeds: list[int],
                    callback: Callable[[int, torch.Tensor], None] | None = None) -> torch.Tensor:
        """Ancestral sampling over all T steps with the fixed posterior variance; no clipping."""
        z, y = self._prep(model, x_T, y)
        B = z.shape[0]
        if len(seeds) != B:
            raise ValueError("one seed per sample is required")
        gens = self.step_noise_generators(seeds)
        for i in range(self.T - 1, -1, -1):
            t = torch.full((B,), i, dtype=torch.long, device=self.device)
            eps_hat = model(z, t, y)
            mu = (z - self.betas[i] * eps_hat / self.sqrt_one_minus_alpha_bar[i]) / torch.sqrt(self.alphas[i])
            if i > 0:
                noise = torch.stack([torch.randn(z.shape[1:], generator=g) for g in gens]).to(self.device)
                z = mu + torch.sqrt(self.posterior_variance[i]) * noise
            else:
                z = mu
            if callback:
                callback(i, z)
        return z

    @torch.no_grad()
    def ddim_sample(self, model, x_T: torch.Tensor, y: torch.Tensor,
                    callback: Callable[[int, torch.Tensor], None] | None = None) -> torch.Tensor:
        """Deterministic DDIM (eta=0) over upstream ``space_timesteps(T, "ddim50")``; no clipping."""
        z, y = self._prep(model, x_T, y)
        B = z.shape[0]
        seq = self.ddim_indices + [-1]
        for i, j in zip(seq[:-1], seq[1:]):
            t = torch.full((B,), i, dtype=torch.long, device=self.device)
            eps_hat = model(z, t, y)
            z0_hat = self.predict_z0(z, i, eps_hat)
            A_j = self.alpha_bar[j] if j >= 0 else torch.tensor(1.0, device=self.device)
            z = torch.sqrt(A_j) * z0_hat + torch.sqrt(1.0 - A_j) * eps_hat
            if callback:
                callback(i, z)
        return z

    def sample(self, model, sampler: str, x_T: torch.Tensor, y: torch.Tensor, seeds: list[int]) -> torch.Tensor:
        if sampler == "ddim50":
            if self.ddim_spacing != "ddim50":
                raise ValueError(f"diffusion configured with {self.ddim_spacing}")
            return self.ddim_sample(model, x_T, y)
        if sampler == "ddpm1000":
            return self.ddpm_sample(model, x_T, y, seeds)
        raise ValueError(f"unknown sampler {sampler!r}")

    @staticmethod
    def sampler_steps(sampler: str) -> int:
        return {"ddim50": 50, "ddpm1000": 1000}[sampler]
