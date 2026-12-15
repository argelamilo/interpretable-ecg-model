from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ecg_representation.generator import GeneratorSettings, simulate_peaks
from ecg_representation.leads import INDEPENDENT, complete_leads
from ecg_representation.parameters import WAVES
from ecg_representation.ptbxl import FIT_MARGIN_S, INDEPENDENT_INDEX, fit_window, flat_tail_start, highpass, highpass_tensor

SEGMENTS_S = {"P": (-0.25, -0.08), "QRS": (-0.08, 0.08), "T": (0.08, 0.45)}


@dataclass
class Fit:
    theta: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    z_start: torch.Tensor
    leads: torch.Tensor
    window: tuple[int, int]
    history: list[float]


def model_leads(
    theta: torch.Tensor, a: torch.Tensor, b: torch.Tensor, z_start: torch.Tensor, peaks: np.ndarray, n_samples: int, settings: GeneratorSettings
) -> torch.Tensor:
    params = torch.cat([theta.expand(a.shape[0], -1), a, b], dim=-1)
    independent = simulate_peaks(params, peaks, n_samples, settings, z_start_mv=z_start).ecg
    return highpass_tensor(complete_leads(independent), settings.fs)


def parameter_tensors(rows: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    table = rows.pivot(index="lead", columns="parameter", values="value")
    leads = list(INDEPENDENT)
    thetas = [f"theta_{w}" for w in WAVES]
    theta = table.loc["shared", thetas] if "shared" in table.index else table.loc[leads, thetas]
    a = table.loc[leads, [f"a_{w}" for w in WAVES]]
    b = table.loc[leads, [f"b_{w}" for w in WAVES]]
    z_start = table.loc[leads, "z_start_mv"]
    return tuple(torch.tensor(x.to_numpy(dtype=float), dtype=torch.float64) for x in (theta, a, b, z_start))


def target_leads(signal: np.ndarray, fs: float) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(highpass(signal[:, : flat_tail_start(signal)], fs)))


def initial_parameters(
    reference: torch.Tensor, target: torch.Tensor, peaks: np.ndarray, settings: GeneratorSettings, window: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_leads = len(INDEPENDENT)
    theta = reference[:5].clone()
    a = reference[5:10].expand(n_leads, -1).clone()
    b = reference[10:].expand(n_leads, -1).clone()
    z_start = torch.zeros(n_leads, dtype=torch.float64)
    start, stop = window
    unit = model_leads(theta, a, b, z_start, peaks, target.shape[-1], settings)[INDEPENDENT_INDEX, start:stop]
    observed = target[INDEPENDENT_INDEX, start:stop]
    gains = (unit * observed).sum(-1) / unit.pow(2).sum(-1)
    return theta, gains[:, None] * a, b, z_start


def segment_labels(peaks: np.ndarray, start: int, n_samples: int, fs: float) -> np.ndarray:
    labels = np.zeros(n_samples, dtype=np.int64)
    for label, name in ((1, "P"), (3, "T"), (2, "QRS")):
        low, high = SEGMENTS_S[name]
        for r in np.asarray(peaks) - start:
            labels[max(r + round(low * fs), 0) : max(r + round(high * fs), 0)] = label
    return labels


def segment_weights(observed: torch.Tensor, peaks: np.ndarray, start: int, fs: float) -> torch.Tensor:
    n = observed.shape[-1]
    labels = torch.from_numpy(segment_labels(peaks, start, n, fs))
    energy = observed.pow(2).mean(0)
    present = [s for s in range(len(SEGMENTS_S) + 1) if (labels == s).any()]
    weights = torch.zeros(n, dtype=observed.dtype)
    for s in present:
        mask = labels == s
        scale = energy.mean() if s == 0 else energy[mask].mean()
        weights[mask] = n / (mask.sum() * scale * len(present))
    return weights


def fit_recording(
    target: torch.Tensor,
    peaks: np.ndarray,
    settings: GeneratorSettings,
    reference: torch.Tensor,
    iterations: int = 4000,
    lr: float = 0.01,
    per_lead_theta: bool = False,
    segment_loss: bool = False,
) -> Fit:
    n = target.shape[-1]
    window = fit_window(peaks, n, settings.fs, FIT_MARGIN_S)
    start, stop = window
    if stop <= start:
        raise ValueError("The fit window is empty")
    theta, a, b, z_start = initial_parameters(reference, target, peaks, settings, window)
    if per_lead_theta:
        theta = theta.expand(a.shape[0], -1).clone()
    variables = [v.clone().requires_grad_(True) for v in (theta, a, b.log(), z_start)]
    optimizer = torch.optim.Adam(variables, lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations)
    observed = target[..., start:stop]
    weights = segment_weights(observed, peaks, start, settings.fs) if segment_loss else torch.ones(stop - start, dtype=observed.dtype)
    history = []
    for _ in range(iterations):
        optimizer.zero_grad()
        theta, a, log_b, z_start = variables
        squared = (model_leads(theta, a, log_b.exp(), z_start, peaks, n, settings)[..., start:stop] - observed).pow(2)
        (squared * weights).mean().backward()
        optimizer.step()
        schedule.step()
        history.append(float(squared.mean()))
    theta, a, log_b, z_start = (v.detach() for v in variables)
    leads = model_leads(theta, a, log_b.exp(), z_start, peaks, n, settings)
    return Fit(theta=theta, a=a, b=log_b.exp(), z_start=z_start, leads=leads, window=window, history=history)
