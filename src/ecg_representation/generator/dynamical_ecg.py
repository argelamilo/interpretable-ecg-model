r"""Phase-domain form of the McSharry et al. (2003) dynamical ECG model.

Mathematical background (report Sec. 4.2)
-----------------------------------------
The full model integrates

    dz/dt = - sum_i a_i * dtheta_i * exp(-dtheta_i^2 / (2 b_i^2)) - (z - z0),

while the phase advances as d(theta)/dt = omega on the unit limit cycle.
Neglecting the relaxation term -(z - z0) and treating omega as constant, the
chain rule gives dz/dtheta = (dz/dt) / omega, which integrates in closed form
(since d/dx [b^2 exp(-x^2 / 2b^2)] = -x exp(-x^2 / 2b^2)):

    z(theta) = z0 + sum_i (a_i b_i^2 / omega) * exp(-dtheta_i^2 / (2 b_i^2)).     (report Eq. 6)

Each wave therefore contributes a Gaussian bump in the phase domain centred at
theta_i, with phase-domain standard deviation b_i and peak height a_i b_i^2 / omega.
No numerical integration is needed.

Implementation decisions
------------------------
* **Phase difference.** The report writes dtheta_i = (theta - theta_i) mod 2 pi.
  We use the *centred* representative in [-pi, pi):

      dtheta_i = ((theta - theta_i + pi) mod 2 pi) - pi.

  This is the same angle modulo 2 pi, but chosen so that the Gaussian is
  symmetric around theta_i. Taking the representative in [0, 2 pi) instead
  would keep only the right half of each bump (dtheta near 0 from below would
  map to near 2 pi, where the Gaussian vanishes).
* **Phase grid.** One beat is sampled on N equispaced phases in [-pi, pi)
  (endpoint excluded because -pi and pi are the same point on the cycle), with
  the R event at theta = 0. The time axis is t = theta / omega, relative to R.
* **Units.** The output is in the model's own units. The reference parameters
  with omega = 2 pi rad/s give an R peak of about 0.05 units, not ~1 mV;
  McSharry's ECGSYN software rescales its output to a mV range afterwards.
  No rescaling is applied here, so the parameters keep exactly the meaning of
  Eq. 6.
* **No heart-rate dependent rescaling of theta_i / b_i** (as done in ECGSYN)
  is applied; the report's formulation is followed.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from ecg_representation.generator.parameters import unpack_parameters, validate_parameters

TWO_PI = 2.0 * math.pi


def phase_grid(
    n_samples: int, *, dtype: torch.dtype = torch.float32, device: torch.device | str | None = None
) -> torch.Tensor:
    """``n_samples`` equispaced phases on ``[-pi, pi)``, with the R event at phase 0."""
    if not isinstance(n_samples, int) or n_samples < 2:
        raise ValueError(f"n_samples must be an integer >= 2, got {n_samples!r}")
    k = torch.arange(n_samples, dtype=torch.float64, device=device)
    return (-math.pi + TWO_PI * k / n_samples).to(dtype)


def wrap_phase(x: torch.Tensor) -> torch.Tensor:
    """Map angles to their representative in ``[-pi, pi)``.

    The derivative with respect to ``x`` is 1 everywhere except on the wrap
    points, so gradients pass through unchanged.
    """
    return torch.remainder(x + math.pi, TWO_PI) - math.pi


def phase_to_time(phase: torch.Tensor | float, omega: torch.Tensor | float) -> torch.Tensor | float:
    """Convert phase (rad, relative to R) to time (s, relative to R): ``t = theta / omega``."""
    return phase / omega


def peak_amplitude(a: torch.Tensor, b: torch.Tensor, omega: torch.Tensor | float) -> torch.Tensor:
    """Peak height ``a_i b_i^2 / omega`` of each *individual* Gaussian contribution.

    The extremum of the summed waveform near theta_i can differ from this value
    because neighbouring waves (notably Q, R, S) overlap.
    """
    return a * b**2 / omega


def _as_batch_column(value: torch.Tensor | float, name: str, batch: int, like: torch.Tensor) -> torch.Tensor:
    """Turn a scalar or a ``(B,)`` tensor into a ``(B or 1, 1)`` tensor for broadcasting."""
    t = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if t.dim() == 0:
        return t.reshape(1, 1)
    if t.dim() == 1 and t.shape[0] == batch:
        return t.reshape(batch, 1)
    raise ValueError(f"{name} must be a scalar or have shape ({batch},), got {tuple(t.shape)}")


def component_waveforms(
    z: torch.Tensor,
    phase: torch.Tensor,
    omega: torch.Tensor | float,
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Individual P, Q, R, S, T contributions ``a_i b_i^2 / omega * exp(-dtheta_i^2 / 2 b_i^2)``.

    Args:
        z: Morphological parameters, shape ``(15,)`` or ``(B, 15)``.
        phase: Phase grid, shape ``(N,)``, same dtype/device as ``z``.
        omega: Angular velocity in rad/s, scalar or shape ``(B,)``; must be > 0.
        validate: Check parameter constraints and shapes (cheap; disable only in
            hot loops where constraints are guaranteed by construction).

    Returns:
        Tensor of shape ``(5, N)`` or ``(B, 5, N)`` (matching the batching of ``z``).
    """
    if validate:
        validate_parameters(z)
        if not isinstance(phase, torch.Tensor) or phase.dim() != 1:
            raise ValueError("phase must be a 1-D tensor")
        if phase.dtype != z.dtype or phase.device != z.device:
            raise ValueError(f"phase ({phase.dtype}, {phase.device}) must match z ({z.dtype}, {z.device})")

    unbatched = z.dim() == 1
    zb = z.unsqueeze(0) if unbatched else z
    batch = zb.shape[0]

    omega_t = _as_batch_column(omega, "omega", batch, zb)  # (B or 1, 1)
    if validate and not (torch.isfinite(omega_t).all() and (omega_t > 0).all()):
        raise ValueError("omega must be finite and strictly positive")

    theta, a, b = unpack_parameters(zb)  # each (B, 5)
    dtheta = wrap_phase(phase.view(1, 1, -1) - theta.unsqueeze(-1))  # (B, 5, N)
    b2 = (b**2).unsqueeze(-1)  # (B, 5, 1)
    gauss = torch.exp(-(dtheta**2) / (2.0 * b2))
    components = (a.unsqueeze(-1) * b2 / omega_t.unsqueeze(-1)) * gauss  # (B, 5, N)
    return components.squeeze(0) if unbatched else components


def generate_beat(
    z: torch.Tensor,
    phase: torch.Tensor,
    omega: torch.Tensor | float,
    z0: torch.Tensor | float = 0.0,
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Generate ECG beat(s) from morphological parameters (report Eq. 6).

    ``z(theta) = z0 + sum_i a_i b_i^2 / omega * exp(-dtheta_i^2 / (2 b_i^2))``

    Args:
        z: Morphological parameters, shape ``(15,)`` or ``(B, 15)``
            (ordering: see :mod:`ecg_representation.generator.parameters`).
        phase: Phase grid, shape ``(N,)`` (see :func:`phase_grid`).
        omega: Angular velocity in rad/s (``2 pi / RR``), scalar or ``(B,)``.
        z0: Baseline level, scalar or ``(B,)``.
        validate: Check constraints and shapes before generating.

    Returns:
        Beat(s) of shape ``(N,)`` or ``(B, N)``. Differentiable w.r.t. ``z``
        (and ``omega``/``z0`` if they are tensors requiring grad).
    """
    components = component_waveforms(z, phase, omega, validate=validate)
    beats = components.sum(dim=-2)  # (N,) or (B, N)
    if z.dim() == 1:
        z0_t = torch.as_tensor(z0, dtype=z.dtype, device=z.device)
        if z0_t.dim() != 0:
            raise ValueError("z0 must be a scalar for an unbatched parameter vector")
        return beats + z0_t
    return beats + _as_batch_column(z0, "z0", z.shape[0], z)


class DynamicalECGGenerator(nn.Module):
    """Fixed, differentiable decoder ``g(z; omega)`` on a stored phase grid.

    The module holds **no trainable parameters**: the phase grid is a buffer,
    so it follows ``.to(device)`` but is never updated by an optimiser.
    """

    def __init__(self, n_samples: int, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.n_samples = n_samples
        self.register_buffer("phase", phase_grid(n_samples, dtype=dtype))

    def forward(
        self,
        z: torch.Tensor,
        omega: torch.Tensor | float,
        z0: torch.Tensor | float = 0.0,
        *,
        validate: bool = True,
    ) -> torch.Tensor:
        return generate_beat(z, self.phase, omega, z0, validate=validate)

    def extra_repr(self) -> str:
        return f"n_samples={self.n_samples}"
