"""Parameter vector [theta_P..theta_T, a_P..a_T, b_P..b_T], reference values and constraint checks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import torch

from ecg_representation.config import load_yaml

WAVES: tuple[str, ...] = ("P", "Q", "R", "S", "T")
N_WAVES: int = len(WAVES)
PARAMETER_GROUPS: tuple[str, ...] = ("theta", "a", "b")
N_PARAMS: int = len(PARAMETER_GROUPS) * N_WAVES

THETA_SLICE = slice(0, N_WAVES)
A_SLICE = slice(N_WAVES, 2 * N_WAVES)
B_SLICE = slice(2 * N_WAVES, 3 * N_WAVES)

PARAMETER_NAMES: tuple[str, ...] = tuple(f"{g}_{w}" for g in PARAMETER_GROUPS for w in WAVES)

DEFAULT_REFERENCE_CONFIG = "configs/mcsharry_reference.yaml"


def parameter_index(name: str) -> int:
    """Index of a parameter such as ``"b_R"`` in the vector."""
    try:
        return PARAMETER_NAMES.index(name)
    except ValueError as err:
        raise KeyError(f"Unknown parameter {name!r}; expected one of {PARAMETER_NAMES}") from err


def unpack_parameters(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split ``(..., 15)`` into ``(theta, a, b)``, each ``(..., 5)``."""
    if z.shape[-1] != N_PARAMS:
        raise ValueError(f"Parameter vector must have last dimension {N_PARAMS}, got shape {tuple(z.shape)}")
    return z[..., THETA_SLICE], z[..., A_SLICE], z[..., B_SLICE]


@dataclass(frozen=True)
class ReferenceParameters:
    """Table I values of McSharry et al. (2003)."""

    theta: tuple[float, ...]
    a: tuple[float, ...]
    b: tuple[float, ...]
    time_s: tuple[float, ...]
    source: str

    def as_vector(self, dtype: torch.dtype = torch.float32, device: torch.device | str | None = None) -> torch.Tensor:
        return torch.tensor(self.theta + self.a + self.b, dtype=dtype, device=device)

    @property
    def signs(self) -> tuple[int, ...]:
        return tuple(1 if v > 0 else -1 for v in self.a)


def load_reference_parameters(path: str | Path = DEFAULT_REFERENCE_CONFIG) -> ReferenceParameters:
    cfg = load_yaml(path)
    if tuple(cfg["waves"]) != WAVES:
        raise ValueError(f"Reference config must list waves in order {WAVES}, got {cfg['waves']}")
    theta = tuple(float(Fraction(str(f))) * math.pi for f in cfg["theta_over_pi"])
    ref = ReferenceParameters(
        theta=theta,
        a=tuple(float(v) for v in cfg["a"]),
        b=tuple(float(v) for v in cfg["b"]),
        time_s=tuple(float(v) for v in cfg["time_s"]),
        source=str(cfg["source"]),
    )
    for name in ("theta", "a", "b", "time_s"):
        if len(getattr(ref, name)) != N_WAVES:
            raise ValueError(f"Reference config entry {name!r} must have {N_WAVES} values")
    validate_parameters(ref.as_vector(torch.float64))
    if any(v == 0 for v in ref.a):
        raise ValueError("Reference scale parameters a_i must be non-zero.")
    return ref


def validate_parameters(z: torch.Tensor, *, check_ordering: bool = True) -> None:
    """Raise unless ``z`` has finite values, b_i > 0, theta_i in [-pi, pi) and theta_P < ... < theta_T."""
    if not isinstance(z, torch.Tensor):
        raise TypeError(f"Parameters must be a torch.Tensor, got {type(z).__name__}")
    if z.dim() not in (1, 2) or z.shape[-1] != N_PARAMS:
        raise ValueError(f"Parameters must have shape ({N_PARAMS},) or (B, {N_PARAMS}), got {tuple(z.shape)}")
    if not z.is_floating_point():
        raise TypeError(f"Parameters must be a floating-point tensor, got {z.dtype}")
    with torch.no_grad():
        if not torch.isfinite(z).all():
            raise ValueError("Parameters contain NaN or infinite values.")
        theta, _, b = unpack_parameters(z)
        if (b <= 0).any():
            raise ValueError("Width parameters b_i must be strictly positive.")
        if ((theta < -math.pi) | (theta >= math.pi)).any():
            raise ValueError("Position parameters theta_i must lie in [-pi, pi).")
        if check_ordering and (torch.diff(theta, dim=-1) <= 0).any():
            raise ValueError("Position parameters must be strictly ordered: theta_P < theta_Q < theta_R < theta_S < theta_T.")


def check_reference_signs(z: torch.Tensor, reference: ReferenceParameters) -> None:
    """Raise unless every a_i has the sign of its reference value."""
    _, a, _ = unpack_parameters(z)
    ref_signs = torch.tensor(reference.signs, dtype=a.dtype, device=a.device)
    with torch.no_grad():
        if (torch.sign(a) != ref_signs).any():
            raise ValueError(f"Scale parameters a_i must keep the reference signs {reference.signs}.")
