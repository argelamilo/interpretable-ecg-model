"""VAE with a CNN encoder, a logistic prior on the latent coordinates and the fixed ECG model as decoder."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ecg_representation.generator import DynamicalECGGenerator, generate_beat, phase_grid
from ecg_representation.parameters import N_PARAMS
from ecg_representation.sampling import SamplingBox, check_box

LOG_2PI = math.log(2 * math.pi)
LOG_SIGMA_MIN = -10.0
LOG_SIGMA_MAX = 2.0


class LatentSpace(nn.Module):
    """Maps latent u to parameters low + (high - low) * sigmoid(u) inside the sampling box."""

    def __init__(self, box: SamplingBox) -> None:
        super().__init__()
        check_box(box)
        self.register_buffer("low", box.low.clone())
        self.register_buffer("high", box.high.clone())

    def to_box(self, u: torch.Tensor) -> torch.Tensor:
        return self.low + (self.high - self.low) * torch.sigmoid(u)

    def from_box(self, v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return torch.logit(((v - self.low) / (self.high - self.low)).clamp(eps, 1 - eps))

    @staticmethod
    def log_prior(u: torch.Tensor) -> torch.Tensor:
        """Standard logistic log density summed over the last dimension."""
        return -(F.softplus(u) + F.softplus(-u)).sum(dim=-1)


class BeatEncoder(nn.Module):
    """1D CNN from beats ``(B, n_samples)`` to the Gaussian mean and log standard deviation ``(B, latent_dim)``."""

    def __init__(
        self,
        n_samples: int,
        latent_dim: int,
        *,
        input_scale: float = 1.0,
        rr_range: Sequence[float] = (0.6, 1.3),
        channels: Sequence[int] = (32, 64, 128, 128, 256),
        kernel_size: int = 7,
        hidden: int = 256,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd.")
        layers: list[nn.Module] = []
        c_in = 1
        for c_out in channels:
            layers += [
                nn.Conv1d(c_in, c_out, kernel_size, stride=2, padding=kernel_size // 2),
                nn.GroupNorm(8 if c_out % 8 == 0 else 1, c_out),
                nn.GELU(),
            ]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 1, n_samples)).numel()
        self.head = nn.Sequential(nn.Linear(n_flat + 1, hidden), nn.GELU(), nn.Linear(hidden, 2 * latent_dim))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("input_scale", torch.tensor(float(input_scale)))
        self.register_buffer("log_rr_range", torch.log(torch.tensor([float(r) for r in rr_range])))
        self.n_samples = n_samples

    def forward(self, x: torch.Tensor, rr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 2 or x.shape[1] != self.n_samples:
            raise ValueError(f"Expected beats of shape (B, {self.n_samples}), got {tuple(x.shape)}.")
        if rr.shape != (x.shape[0],):
            raise ValueError(f"Expected RR of shape ({x.shape[0]},), got {tuple(rr.shape)}.")
        low, high = self.log_rr_range
        rr_feature = 2 * (torch.log(rr.to(x.dtype)) - low) / (high - low) - 1
        h = self.features((x * self.input_scale).unsqueeze(1)).flatten(1)
        mu, raw = self.head(torch.cat([h, rr_feature.unsqueeze(-1)], dim=-1)).chunk(2, dim=-1)
        return mu, raw.clamp(LOG_SIGMA_MIN, LOG_SIGMA_MAX)


def normal_log_prob(u: torch.Tensor, mu: torch.Tensor, log_sigma: torch.Tensor) -> torch.Tensor:
    return (-0.5 * ((u - mu) / log_sigma.exp()) ** 2 - log_sigma - 0.5 * LOG_2PI).sum(dim=-1)


class ParameterVAE(nn.Module):
    def __init__(
        self,
        box: SamplingBox,
        *,
        n_samples: int,
        z0: float,
        sigma_x: float,
        input_scale: float,
        rr_range: Sequence[float],
        encoder_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if not sigma_x > 0:
            raise ValueError("sigma_x must be positive.")
        self.latent = LatentSpace(box)
        self.encoder = BeatEncoder(
            n_samples, N_PARAMS, input_scale=input_scale, rr_range=rr_range, **dict(encoder_kwargs or {})
        )
        self.generator = DynamicalECGGenerator(n_samples)
        self.z0 = float(z0)
        self.sigma_x = float(sigma_x)
        self.to(torch.float32)

    def encode(self, x: torch.Tensor, rr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x, rr)

    def decode(self, u: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        params = self.latent.to_box(u).reshape(-1, N_PARAMS)
        omega = (2 * math.pi / rr.to(u.dtype)).expand(u.shape[:-1]).reshape(-1)
        beats = self.generator(params, omega, self.z0, validate=False)
        return beats.reshape(*u.shape[:-1], -1)

    def loss(self, x: torch.Tensor, rr: torch.Tensor, mc_samples: int = 1) -> dict[str, torch.Tensor]:
        """Negative ELBO with a Gaussian likelihood and a Monte Carlo KL estimate, averaged over the batch."""
        mu, log_sigma = self.encode(x, rr)
        eps = torch.randn((mc_samples, *mu.shape), dtype=mu.dtype, device=mu.device)
        u = mu + log_sigma.exp() * eps
        squared = ((x - self.decode(u, rr)) / self.sigma_x) ** 2
        n = x.shape[-1]
        log_lik = -0.5 * squared.sum(dim=-1) - n * (math.log(self.sigma_x) + 0.5 * LOG_2PI)
        kl = normal_log_prob(u, mu, log_sigma) - self.latent.log_prior(u)
        return {
            "loss": -(log_lik - kl).mean(),
            "nll": -log_lik.mean(),
            "kl": kl.mean(),
            "rmse": squared.mean().sqrt() * self.sigma_x,
        }


class ParameterAE(ParameterVAE):
    def loss(self, x: torch.Tensor, rr: torch.Tensor, mc_samples: int = 1) -> dict[str, torch.Tensor]:
        mu, _ = self.encode(x, rr)
        squared = ((x - self.decode(mu, rr)) / self.sigma_x) ** 2
        n = x.shape[-1]
        nll = 0.5 * squared.sum(dim=-1) + n * (math.log(self.sigma_x) + 0.5 * LOG_2PI)
        return {
            "loss": nll.mean(),
            "nll": nll.mean(),
            "kl": torch.zeros((), dtype=mu.dtype, device=mu.device),
            "rmse": squared.mean().sqrt() * self.sigma_x,
        }


MODEL_TYPES = {"vae": ParameterVAE, "ae": ParameterAE}


def reference_input_scale(box: SamplingBox, omega: float, n_samples: int) -> float:
    """Inverse of the largest absolute value of the reference beat."""
    beat = generate_beat(box.reference, phase_grid(n_samples, dtype=torch.float64), omega)
    return float(1.0 / beat.abs().max())


def build_model(run_config: Mapping[str, Any]) -> ParameterVAE:
    return MODEL_TYPES[run_config.get("model_type", "vae")](
        SamplingBox.from_dict(run_config["box"]),
        n_samples=int(run_config["n_samples"]),
        z0=float(run_config["z0"]),
        sigma_x=float(run_config["sigma_x"]),
        input_scale=float(run_config["input_scale"]),
        rr_range=[float(r) for r in run_config["rr_range"]],
        encoder_kwargs=run_config["encoder"],
    )
