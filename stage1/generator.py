"""McSharry et al. (2003) ECG model: the periodic steady-state beat decoder."""

from __future__ import annotations

import math

import torch
from torch import nn

from ecg_representation.parameters import unpack_parameters, validate_parameters

TWO_PI = 2.0 * math.pi


def phase_grid(
    n_samples: int, *, dtype: torch.dtype = torch.float32, device: torch.device | str | None = None
) -> torch.Tensor:
    """``n_samples`` equispaced phases on ``[-pi, pi)``."""
    if not isinstance(n_samples, int) or n_samples < 2:
        raise ValueError(f"n_samples must be an integer >= 2, got {n_samples!r}")
    k = torch.arange(n_samples, dtype=torch.float64, device=device)
    return (-math.pi + TWO_PI * k / n_samples).to(dtype)


def wrap_phase(x: torch.Tensor) -> torch.Tensor:
    """Map angles to ``[-pi, pi)``."""
    return torch.remainder(x + math.pi, TWO_PI) - math.pi


def _as_column(value: torch.Tensor | float, name: str, batch: int, like: torch.Tensor) -> torch.Tensor:
    t = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if t.dim() == 0:
        return t.reshape(1, 1)
    if t.dim() == 1 and t.shape[0] == batch:
        return t.reshape(batch, 1)
    raise ValueError(f"{name} must be a scalar or have shape ({batch},), got {tuple(t.shape)}")


def _check_omega(omega: torch.Tensor) -> None:
    if not (torch.isfinite(omega).all() and (omega > 0).all()):
        raise ValueError("omega must be finite and strictly positive")


def generate_beat(
    z: torch.Tensor,
    phase: torch.Tensor,
    omega: torch.Tensor | float,
    z0: torch.Tensor | float = 0.0,
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Periodic beat of the model with constant omega, from Z_k = F_k / (1 + i k omega) (FFT over the phase grid)."""
    if validate:
        validate_parameters(z)
        if not isinstance(phase, torch.Tensor) or phase.dim() != 1:
            raise ValueError("phase must be a 1-D tensor")
        if phase.dtype != z.dtype or phase.device != z.device:
            raise ValueError(f"phase ({phase.dtype}, {phase.device}) must match z ({z.dtype}, {z.device})")
        if not torch.equal(phase, phase_grid(phase.numel(), dtype=phase.dtype, device=phase.device)):
            raise ValueError("phase must be the full-cycle grid phase_grid(N)")
    unbatched = z.dim() == 1
    zb = z.unsqueeze(0) if unbatched else z
    w = _as_column(omega, "omega", zb.shape[0], zb)
    if validate:
        _check_omega(w)

    theta, a, b = unpack_parameters(zb)
    d = wrap_phase(phase.view(1, 1, -1) - theta.unsqueeze(-1))
    forcing = -(a.unsqueeze(-1) * d * torch.exp(-(d**2) / (2.0 * b.unsqueeze(-1) ** 2))).sum(dim=-2)

    n = phase.numel()
    k = torch.arange(n // 2 + 1, dtype=zb.dtype, device=zb.device)
    frequency = k * w
    denominator = torch.complex(torch.ones_like(frequency), frequency)
    spectrum = torch.fft.rfft(forcing, dim=-1) / denominator * (k > 0).to(zb.dtype)
    beats = torch.fft.irfft(spectrum, n=n, dim=-1)

    if unbatched:
        z0_t = torch.as_tensor(z0, dtype=z.dtype, device=z.device)
        if z0_t.dim() != 0:
            raise ValueError("z0 must be a scalar for an unbatched parameter vector")
        return beats.squeeze(0) + z0_t
    return beats + _as_column(z0, "z0", zb.shape[0], zb)


def wave_extrema(beat: torch.Tensor, phase: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    theta, a, b = unpack_parameters(z)
    positions = []
    for t, s, w in zip(theta.tolist(), a.tolist(), b.tolist()):
        window = wrap_phase(phase - t).abs() <= 2 * w
        values = beat[window] if s > 0 else -beat[window]
        positions.append(phase[window][values.argmax()])
    return torch.stack(positions)


class DynamicalECGGenerator(nn.Module):
    """Fixed decoder on a stored phase grid."""

    def __init__(self, n_samples: int, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.n_samples = n_samples
        self.register_buffer("phase", phase_grid(n_samples, dtype=dtype))

    def forward(
        self, z: torch.Tensor, omega: torch.Tensor | float, z0: torch.Tensor | float = 0.0, *, validate: bool = True
    ) -> torch.Tensor:
        return generate_beat(z, self.phase, omega, z0, validate=validate)

    def extra_repr(self) -> str:
        return f"n_samples={self.n_samples}"
