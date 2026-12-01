"""Uniform sampling of the 15 parameters in an admissible box around the reference values."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from ecg_representation.parameters import (
    N_PARAMS,
    ReferenceParameters,
    unpack_parameters,
    validate_parameters,
)


@dataclass(frozen=True)
class SamplingBox:
    reference: torch.Tensor
    low: torch.Tensor
    high: torch.Tensor

    def to_dict(self) -> dict[str, list[float]]:
        return {"reference": self.reference.tolist(), "low": self.low.tolist(), "high": self.high.tolist()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SamplingBox:
        return cls(*(torch.tensor(data[key], dtype=torch.float64) for key in ("reference", "low", "high")))


def check_box(box: SamplingBox) -> None:
    """Raise unless every point of the box has b_i > 0, ordered theta_i in [-pi, pi) and the reference signs of a_i."""
    for name in ("reference", "low", "high"):
        if getattr(box, name).shape != (N_PARAMS,):
            raise ValueError(f"Box {name} must have shape ({N_PARAMS},).")
    if not (box.low < box.high).all():
        raise ValueError("Every interval must have low < high.")
    if ((box.reference < box.low) | (box.reference > box.high)).any():
        raise ValueError("The reference must lie inside the box.")
    theta_lo, a_lo, b_lo = unpack_parameters(box.low)
    theta_hi, a_hi, _ = unpack_parameters(box.high)
    if (theta_lo < -math.pi).any() or (theta_hi >= math.pi).any():
        raise ValueError("Position intervals must lie inside [-pi, pi).")
    if (theta_hi[:-1] >= theta_lo[1:]).any():
        raise ValueError("Position intervals of neighbouring waves overlap, so the wave order is not guaranteed.")
    if (b_lo <= 0).any():
        raise ValueError("Width intervals must be strictly positive.")
    if ((a_lo <= 0) & (a_hi >= 0)).any():
        raise ValueError("Scale intervals must not contain zero, so that the sign of every a_i is kept.")


def make_box(reference: ReferenceParameters, theta_abs: float, a_rel: float, b_rel: float) -> SamplingBox:
    """Box ``theta_i +- theta_abs``, ``a_i * (1 +- a_rel)``, ``b_i * (1 +- b_rel)``."""
    if not theta_abs > 0:
        raise ValueError("theta_abs must be positive.")
    for name, rel in (("a_rel", a_rel), ("b_rel", b_rel)):
        if not 0 < rel < 1:
            raise ValueError(f"{name} must lie in (0, 1), got {rel}.")
    ref = reference.as_vector(torch.float64)
    theta, a, b = unpack_parameters(ref)
    a_ends = torch.stack([a * (1 - a_rel), a * (1 + a_rel)])
    low = torch.cat([theta - theta_abs, a_ends.min(dim=0).values, b * (1 - b_rel)])
    high = torch.cat([theta + theta_abs, a_ends.max(dim=0).values, b * (1 + b_rel)])
    box = SamplingBox(ref, low, high)
    check_box(box)
    return box


def box_from_config(sampling_cfg: Mapping[str, Any], reference: ReferenceParameters) -> SamplingBox:
    return make_box(
        reference, float(sampling_cfg["theta_abs"]), float(sampling_cfg["a_rel"]), float(sampling_cfg["b_rel"])
    )


def sample_joint(box: SamplingBox, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """``n`` vectors with all 15 parameters drawn independently and uniformly from their intervals."""
    u = torch.rand(n, N_PARAMS, generator=generator, dtype=torch.float64)
    z = box.low + (box.high - box.low) * u
    validate_parameters(z)
    return z


def sample_rr(low: float, high: float, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    if not 0 < low < high:
        raise ValueError(f"RR range must satisfy 0 < low < high, got ({low}, {high})")
    return low + (high - low) * torch.rand(n, generator=generator, dtype=torch.float64)
