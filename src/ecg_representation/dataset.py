"""Synthetic dataset of parameters, RR intervals and their decoded beats, stored as one ``.npz`` file."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from ecg_representation.generator import generate_beat, phase_grid
from ecg_representation.parameters import N_PARAMS, validate_parameters
from ecg_representation.sampling import SamplingBox, sample_joint, sample_rr

SPLITS = {"train": 0, "val": 1, "test": 2}


def _decode(params: torch.Tensor, rr: torch.Tensor, z0: float, n_samples: int, chunk_size: int) -> np.ndarray:
    omega = 2 * math.pi / rr
    phase = phase_grid(n_samples, dtype=torch.float64)
    beats = torch.cat(
        [
            generate_beat(params[start : start + chunk_size], phase, omega[start : start + chunk_size], z0)
            for start in range(0, len(params), chunk_size)
        ]
    )
    return beats.numpy().astype(np.float32)


def _package(beats: np.ndarray, params: torch.Tensor, rr: torch.Tensor, box: SamplingBox, z0: float, seed: int, **extra):
    return {
        "beats": beats,
        "params": params.numpy(),
        "rr": rr.numpy(),
        "z0": np.array(float(z0)),
        "seed": np.array(int(seed)),
        "box_reference": box.reference.numpy(),
        "box_low": box.low.numpy(),
        "box_high": box.high.numpy(),
        **extra,
    }


def generate_dataset(
    box: SamplingBox,
    n_beats: int,
    rr_range: Sequence[float],
    *,
    z0: float,
    n_samples: int,
    seed: int,
    split_fractions: Sequence[float] = (0.7, 0.15, 0.15),
    chunk_size: int = 5000,
) -> dict[str, np.ndarray]:
    if len(split_fractions) != 3 or abs(sum(split_fractions) - 1.0) > 1e-9:
        raise ValueError("split_fractions must be three fractions summing to 1.")
    generator = torch.Generator().manual_seed(seed)
    params = sample_joint(box, n_beats, generator)
    rr = sample_rr(float(rr_range[0]), float(rr_range[1]), n_beats, generator)
    beats = _decode(params, rr, z0, n_samples, chunk_size)
    order = torch.randperm(n_beats, generator=generator).numpy()
    n_train = int(round(split_fractions[0] * n_beats))
    n_val = int(round(split_fractions[1] * n_beats))
    split = np.full(n_beats, SPLITS["test"], dtype=np.int64)
    split[order[:n_train]] = SPLITS["train"]
    split[order[n_train : n_train + n_val]] = SPLITS["val"]
    return _package(beats, params, rr, box, z0, seed, split=split)


def generate_one_at_a_time(
    box: SamplingBox,
    n_values: int,
    rr_range: Sequence[float],
    *,
    z0: float,
    n_samples: int,
    seed: int,
    chunk_size: int = 5000,
) -> dict[str, np.ndarray]:
    generator = torch.Generator().manual_seed(seed)
    varied = torch.arange(N_PARAMS).repeat_interleave(n_values)
    params = box.reference.repeat(len(varied), 1)
    u = torch.rand(len(varied), generator=generator, dtype=torch.float64)
    params[torch.arange(len(varied)), varied] = box.low[varied] + (box.high[varied] - box.low[varied]) * u
    validate_parameters(params)
    rr = sample_rr(float(rr_range[0]), float(rr_range[1]), len(varied), generator)
    beats = _decode(params, rr, z0, n_samples, chunk_size)
    return _package(beats, params, rr, box, z0, seed, varied=varied.numpy())


def box_of(data: dict[str, np.ndarray]) -> SamplingBox:
    return SamplingBox(*(torch.from_numpy(data[key]) for key in ("box_reference", "box_low", "box_high")))


def select(data: dict[str, np.ndarray], split: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mask = data["split"] == SPLITS[split]
    return tuple(torch.from_numpy(data[key][mask]) for key in ("beats", "params", "rr"))


def save_dataset(path: str | Path, data: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)


def load_dataset(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as file:
        return {key: file[key] for key in file.files}
