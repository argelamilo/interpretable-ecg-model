"""Predicted parameters (posterior medians) and their errors against the true parameters."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from ecg_representation.model import ParameterVAE
from ecg_representation.parameters import PARAMETER_NAMES
from ecg_representation.training import CHECKPOINT_FILE


@torch.no_grad()
def predict(
    model: ParameterVAE, x: torch.Tensor, rr: torch.Tensor, *, batch_size: int = 1024, device: str = "cpu"
) -> tuple[np.ndarray, np.ndarray]:
    """Predicted parameters ``(n, 15)`` and the beats decoded from them ``(n, n_samples)``."""
    model.eval()
    params, beats = [], []
    for start in range(0, len(x), batch_size):
        rr_batch = rr[start : start + batch_size].float().to(device)
        mu, _ = model.encode(x[start : start + batch_size].float().to(device), rr_batch)
        params.append(model.latent.to_box(mu).double().cpu().numpy())
        beats.append(model.decode(mu, rr_batch).double().cpu().numpy())
    return np.concatenate(params), np.concatenate(beats)


def recovery_metrics(
    truth: np.ndarray, estimate: np.ndarray, scale: np.ndarray, names: Sequence[str] = PARAMETER_NAMES
) -> dict[str, dict[str, float]]:
    """RMSE, MAE, R^2 and RMSE / scale per column (``scale``: half-range of the sampling interval for parameters)."""
    out = {}
    for j, name in enumerate(names):
        t, e = truth[:, j], estimate[:, j]
        err = e - t
        rmse = float(np.sqrt(np.mean(err**2)))
        out[name] = {
            "rmse": rmse,
            "mae": float(np.mean(np.abs(err))),
            "r2": float(1 - np.sum(err**2) / np.sum((t - t.mean()) ** 2)),
            "normalized_rmse": rmse / float(scale[j]),
        }
    return out


RECOVERY_CATEGORIES = (
    ("exact", 0.1),
    ("very_accurate", 1.0),
    ("good", 5.0),
    ("moderate", 10.0),
    ("poor", 25.0),
    ("not_recovered", math.inf),
)
_BOUNDS = [bound for _, bound in RECOVERY_CATEGORIES]


def recovery_category(error_pct: float) -> str:
    return RECOVERY_CATEGORIES[int(np.searchsorted(_BOUNDS, error_pct, side="left"))][0]


def recovery_categories(
    truth: np.ndarray, estimate: np.ndarray, width: np.ndarray, names: Sequence[str] = PARAMETER_NAMES
) -> list[dict[str, object]]:
    """Per parameter: median error (% of the sampling width), its category and the share of beats in every category."""
    error_pct = 100 * np.abs(estimate - truth) / width
    rows = []
    for j, name in enumerate(names):
        errors = error_pct[:, j]
        median = float(np.median(errors))
        counts = np.bincount(np.searchsorted(_BOUNDS, errors, side="left"), minlength=len(_BOUNDS))
        rows.append(
            {
                "parameter": name,
                "median_error_pct": median,
                "category": recovery_category(median),
                **{f"share_{label}": float(count) / len(errors) for (label, _), count in zip(RECOVERY_CATEGORIES, counts)},
            }
        )
    return rows


def reconstruction_rmse(x: np.ndarray, reconstruction: np.ndarray) -> np.ndarray:
    difference = np.asarray(x, dtype=np.float64) - np.asarray(reconstruction, dtype=np.float64)
    return np.sqrt(np.mean(difference**2, axis=1))


def reconstruction_summary(rmse: np.ndarray) -> dict[str, float]:
    return {"mean": float(np.mean(rmse)), "median": float(np.median(rmse)), "p95": float(np.percentile(rmse, 95))}


def aggregate_over_seeds(
    rows: Sequence[Mapping[str, object]], group_keys: Sequence[str], value_keys: Sequence[str]
) -> list[dict[str, object]]:
    groups: dict[tuple, list[Mapping[str, object]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in group_keys), []).append(row)
    out = []
    for key, members in groups.items():
        entry: dict[str, object] = dict(zip(group_keys, key))
        entry["n_seeds"] = len(members)
        for value_key in value_keys:
            values = np.array([member[value_key] for member in members], dtype=np.float64)
            entry[f"{value_key}_mean"] = float(values.mean())
            entry[f"{value_key}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
        out.append(entry)
    return out


def find_runs(runs_dir: str | Path, seeds: Sequence[int] | None = None) -> dict[int, Path]:
    runs_dir = Path(runs_dir)
    if seeds is None:
        found = {
            int(path.name.removeprefix("seed_")): path
            for path in sorted(runs_dir.glob("seed_*"))
            if path.name.removeprefix("seed_").isdigit() and (path / CHECKPOINT_FILE).exists()
        }
    else:
        found = {int(seed): runs_dir / f"seed_{int(seed)}" for seed in seeds}
        for seed, path in found.items():
            if not (path / CHECKPOINT_FILE).exists():
                raise FileNotFoundError(f"No checkpoint for seed {seed} in {runs_dir}.")
    if not found:
        raise FileNotFoundError(f"No seed_* run with a checkpoint in {runs_dir}.")
    return dict(sorted(found.items()))


def refine_parameters(
    model: ParameterVAE,
    x: torch.Tensor,
    rr: torch.Tensor,
    *,
    steps: int,
    lr: float,
    record_every: int,
    device: str = "cpu",
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Adam on the latent coordinates of each beat, starting at the encoder output, minimising its reconstruction error through the decoder.

    Returns the recorded steps, the parameters ``(n_records, n, 15)`` and the per-beat reconstruction RMSE ``(n_records, n)``.
    """
    model.eval()
    x, rr = x.float().to(device), rr.float().to(device)
    with torch.no_grad():
        mu, _ = model.encode(x, rr)
    u = mu.clone().requires_grad_(True)
    optimiser = torch.optim.Adam([u], lr=lr)
    recorded, parameters, rmse = [], [], []
    for step in range(steps + 1):
        squared = ((x - model.decode(u, rr)) ** 2).mean(dim=-1)
        if step % record_every == 0 or step == steps:
            recorded.append(step)
            parameters.append(model.latent.to_box(u).detach().double().cpu().numpy())
            rmse.append(squared.detach().sqrt().double().cpu().numpy())
        if step == steps:
            break
        (grad,) = torch.autograd.grad((squared / model.sigma_x**2).sum(), u)
        u.grad = grad
        optimiser.step()
    return recorded, np.stack(parameters), np.stack(rmse)
