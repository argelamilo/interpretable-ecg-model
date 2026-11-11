"""Morphological parameters of the dynamical ECG model and their constraints.

Parameter vector convention
---------------------------
The morphological parameter vector of the report (Eq. 5),

    z = (theta_i, a_i, b_i),  i in {P, Q, R, S, T},

is stored as a flat tensor of length 15, **grouped by parameter type**:

    index  0..4  : theta_P, theta_Q, theta_R, theta_S, theta_T   [rad]
    index  5..9  : a_P,     a_Q,     a_R,     a_S,     a_T       [model units]
    index 10..14 : b_P,     b_Q,     b_R,     b_S,     b_T       [rad]

Grouping by type (rather than per wave) makes it cheap to apply a different
constraint transformation to each block (positions / scales / widths).
Batches have shape ``(B, 15)``.

The angular velocity ``omega`` and baseline ``z0`` are *not* part of this vector
(report Sec. 4.2/4.4): ``omega`` is known from the R peaks and ``z0`` is removed
in preprocessing.

Admissible set Z (used by :func:`validate_parameters`)
------------------------------------------------------
* all values finite;
* widths strictly positive, ``b_i > 0`` (the waveform depends on ``b_i`` only
  through ``b_i**2``, so the sign of ``b_i`` is not identifiable, report Sec. 4.3);
* positions inside one cycle centred on R, ``-pi <= theta_i < pi``;
* positions strictly ordered, ``theta_P < theta_Q < theta_R < theta_S < theta_T``.

Sign preservation of ``a_i`` is an *experimental* constraint of Stage 1, not a
property of the model, and is checked separately by :func:`check_reference_signs`.
"""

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

#: Names of the 15 entries of the parameter vector, in storage order.
PARAMETER_NAMES: tuple[str, ...] = tuple(f"{g}_{w}" for g in PARAMETER_GROUPS for w in WAVES)

#: Physical units of each parameter group (for axis labels and reports).
PARAMETER_UNITS: dict[str, str] = {"theta": "rad", "a": "model units", "b": "rad"}

DEFAULT_REFERENCE_CONFIG = "configs/mcsharry_reference.yaml"


def parameter_index(name: str) -> int:
    """Index of a parameter such as ``"b_R"`` in the flat vector."""
    try:
        return PARAMETER_NAMES.index(name)
    except ValueError as err:
        raise KeyError(f"Unknown parameter {name!r}; expected one of {PARAMETER_NAMES}") from err


def pack_parameters(theta: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Concatenate ``(..., 5)`` blocks into a ``(..., 15)`` parameter vector."""
    for name, t in (("theta", theta), ("a", a), ("b", b)):
        if t.shape[-1] != N_WAVES:
            raise ValueError(f"{name} must have last dimension {N_WAVES}, got shape {tuple(t.shape)}")
    return torch.cat([theta, a, b], dim=-1)


def unpack_parameters(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a ``(..., 15)`` parameter vector into ``(theta, a, b)``, each ``(..., 5)``.

    Returns views, so gradients flow back to ``z``.
    """
    if z.shape[-1] != N_PARAMS:
        raise ValueError(f"Parameter vector must have last dimension {N_PARAMS}, got shape {tuple(z.shape)}")
    return z[..., THETA_SLICE], z[..., A_SLICE], z[..., B_SLICE]


@dataclass(frozen=True)
class ReferenceParameters:
    """Reference parameter values (Table I of McSharry et al., 2003).

    Stored as plain floats so the object is device/dtype independent;
    use :meth:`as_vector` to obtain a tensor.
    """

    theta: tuple[float, ...]
    a: tuple[float, ...]
    b: tuple[float, ...]
    time_s: tuple[float, ...]
    source: str

    def as_vector(self, dtype: torch.dtype = torch.float32, device: torch.device | str | None = None) -> torch.Tensor:
        """Reference parameters as a ``(15,)`` tensor in the storage order of :data:`PARAMETER_NAMES`."""
        return torch.tensor(self.theta + self.a + self.b, dtype=dtype, device=device)

    @property
    def signs(self) -> tuple[int, ...]:
        """Signs of the reference scale parameters ``a_i`` (+1 or -1)."""
        return tuple(1 if v > 0 else -1 for v in self.a)


def load_reference_parameters(path: str | Path = DEFAULT_REFERENCE_CONFIG) -> ReferenceParameters:
    """Load the reference parameters from the YAML file and validate them."""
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
        raise ValueError("Reference scale parameters a_i must be non-zero (their sign is used as a constraint).")
    return ref


def validate_parameters(z: torch.Tensor, *, check_ordering: bool = True) -> None:
    """Check that ``z`` (shape ``(15,)`` or ``(B, 15)``) lies in the admissible set.

    Raises ``TypeError``/``ValueError`` with an explanatory message on violation.
    The check runs without tracking gradients and does not modify ``z``.
    """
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
    """Raise ``ValueError`` unless every ``a_i`` has the same sign as its reference value."""
    _, a, _ = unpack_parameters(z)
    ref_signs = torch.tensor(reference.signs, dtype=a.dtype, device=a.device)
    with torch.no_grad():
        if (torch.sign(a) != ref_signs).any():
            raise ValueError(f"Scale parameters a_i must keep the reference signs {reference.signs}.")
