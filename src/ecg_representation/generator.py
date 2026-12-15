from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ecg_representation.parameters import unpack_parameters

TWO_PI = 2.0 * math.pi
INITIAL_STATE = (1.0, 0.0, 0.04)
MV_RANGE = (-0.4, 1.2)
OMEGA_REF = TWO_PI


@dataclass(frozen=True)
class HeartRateProcess:
    hr_mean: float = 60.0
    hr_std: float = 5.0
    lf_hf: float = 0.5
    f1: float = 0.1
    f2: float = 0.25
    c1: float = 0.01
    c2: float = 0.01
    sf_rr: float = 4.0


@dataclass(frozen=True)
class GeneratorSettings:
    fs: float = 500.0
    tau: float = 1.0
    baseline_mv: float = 0.0
    respiration_hz: float = 0.25
    noise_mv: float = 0.0
    mv_per_unit: float = 1.0


@dataclass(frozen=True)
class Recording:
    t: torch.Tensor
    ecg: torch.Tensor
    phase: torch.Tensor
    rr: torch.Tensor


def rr_process(n: int, process: HeartRateProcess, rng: np.random.Generator) -> np.ndarray:
    if n < 4 or n % 2:
        raise ValueError("n must be an even integer of at least 4")
    f = np.arange(n) * process.sf_rr / n
    low = process.lf_hf * np.exp(-0.5 * ((f - process.f1) / process.c1) ** 2) / math.sqrt(TWO_PI * process.c1**2)
    high = np.exp(-0.5 * ((f - process.f2) / process.c2) ** 2) / math.sqrt(TWO_PI * process.c2**2)
    half = n // 2
    spectrum = (low + high)[:half]
    amplitude = np.sqrt(np.concatenate([spectrum, spectrum[::-1]]))
    phase_half = TWO_PI * rng.random(half - 1)
    phase = np.concatenate([[0.0], phase_half, [0.0], -phase_half[::-1]])
    x = np.fft.ifft(amplitude * np.exp(1j * phase)).real
    rr_mean = 60.0 / process.hr_mean
    rr_std = 60.0 * process.hr_std / process.hr_mean**2
    rr = rr_mean + x * (rr_std / x.std(ddof=1)) if rr_std > 0 else np.full(n, rr_mean)
    if rr.min() <= 0:
        raise ValueError("The heart-rate process produced a non-positive RR interval")
    return rr


def rr_series(duration_s: float, process: HeartRateProcess, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n = 1 << math.ceil(math.log2(max(4.0, duration_s * process.sf_rr + 2.0)))
    return np.arange(n) / process.sf_rr, rr_process(n, process, rng)


def _derivative(
    state: torch.Tensor, omega: torch.Tensor, z0: torch.Tensor, theta: torch.Tensor, a: torch.Tensor, b: torch.Tensor, tau: float
) -> torch.Tensor:
    x, y, z = state.unbind(-1)
    alpha = 1.0 - torch.sqrt(x**2 + y**2)
    delta = torch.remainder(torch.atan2(y, x).unsqueeze(-1) - theta + math.pi, TWO_PI) - math.pi
    forcing = -(a * delta * torch.exp(-(delta**2) / (2.0 * b**2))).sum(dim=-1)
    return torch.stack([alpha * x - omega * y, alpha * y + omega * x, forcing - (z - z0) / tau], dim=-1)


def _integrate(params: torch.Tensor, omega: torch.Tensor, z0: torch.Tensor, h: float, tau: float) -> torch.Tensor:
    theta, a, b = unpack_parameters(params)
    if (b <= 0).any():
        raise ValueError("Width parameters must be strictly positive")
    state = torch.tensor(INITIAL_STATE, dtype=torch.float64).expand(*params.shape[:-1], 3)
    states = [state]
    for w, c in zip(omega, z0):
        k1 = _derivative(state, w[0], c[0], theta, a, b, tau)
        k2 = _derivative(state + 0.5 * h * k1, w[1], c[1], theta, a, b, tau)
        k3 = _derivative(state + 0.5 * h * k2, w[1], c[1], theta, a, b, tau)
        k4 = _derivative(state + h * k3, w[2], c[2], theta, a, b, tau)
        state = state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        states.append(state)
    return torch.stack(states, dim=-2)


def _stages(half_steps: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.stack([half_steps[0:-1:2], half_steps[1::2], half_steps[2::2]], axis=-1))


def simulate(
    params: torch.Tensor,
    rr_times: np.ndarray,
    rr_values: np.ndarray,
    duration_s: float,
    settings: GeneratorSettings,
    rng: np.random.Generator | None = None,
) -> Recording:
    params = torch.as_tensor(params, dtype=torch.float64)
    if settings.noise_mv > 0 and rng is None:
        raise ValueError("A random generator is needed to add noise")
    h = 1.0 / settings.fs
    n_steps = int(round(duration_s * settings.fs))
    t_half = np.arange(2 * n_steps + 1) * (h / 2.0)
    rr_half = np.interp(t_half, np.asarray(rr_times, dtype=np.float64), np.asarray(rr_values, dtype=np.float64))
    z0_half = settings.baseline_mv / settings.mv_per_unit * np.sin(TWO_PI * settings.respiration_hz * t_half)
    trajectory = _integrate(params, _stages(TWO_PI / rr_half), _stages(z0_half), h, settings.tau)
    ecg = settings.mv_per_unit * trajectory[..., 2]
    if settings.noise_mv > 0:
        ecg = ecg + settings.noise_mv * torch.from_numpy(rng.standard_normal(tuple(ecg.shape)))
    return Recording(
        t=torch.arange(n_steps + 1, dtype=torch.float64) * h,
        ecg=ecg,
        phase=torch.atan2(trajectory[..., 1], trajectory[..., 0]),
        rr=torch.from_numpy(rr_half[::2].copy()),
    )


def rhythm_omega(peaks: np.ndarray, n_samples: int, fs: float, warmup_s: float = 0.0) -> tuple[np.ndarray, int]:
    peaks = np.asarray(peaks, dtype=int)
    if len(peaks) < 2 or np.any(np.diff(peaks) <= 0):
        raise ValueError("At least two strictly increasing R peaks are needed")
    first, last = int(peaks[1] - peaks[0]), int(peaks[-1] - peaks[-2])
    before = math.ceil((peaks[0] + warmup_s * fs) / first)
    after = max(math.ceil((n_samples - 1 - peaks[-1]) / last), 0)
    bounds = np.concatenate([peaks[0] - first * np.arange(before, 0, -1), peaks, peaks[-1] + last * np.arange(1, after + 1)])
    lengths = np.diff(bounds)
    start = int(bounds[0])
    return np.repeat(TWO_PI * fs / lengths, lengths)[: n_samples - 1 - start], start


def simulate_rhythm(
    params: torch.Tensor,
    peaks: np.ndarray,
    n_samples: int,
    settings: GeneratorSettings,
    warmup_s: float = 0.0,
    substeps: int = 1,
) -> Recording:
    if settings.baseline_mv != 0 or settings.noise_mv != 0:
        raise ValueError("A recorded rhythm is simulated without baseline wander and noise")
    params = torch.as_tensor(params, dtype=torch.float64)
    omega, start = rhythm_omega(peaks, n_samples, settings.fs, warmup_s)
    stages = torch.from_numpy(np.repeat(omega, substeps)).unsqueeze(-1).expand(-1, 3)
    trajectory = _integrate(params, stages, torch.zeros_like(stages), 1.0 / (settings.fs * substeps), settings.tau)
    kept = trajectory[..., -start * substeps :: substeps, :]
    return Recording(
        t=torch.arange(n_samples, dtype=torch.float64) / settings.fs,
        ecg=settings.mv_per_unit * kept[..., 2],
        phase=torch.atan2(kept[..., 1], kept[..., 0]),
        rr=torch.from_numpy(TWO_PI / np.append(omega[-start:], omega[-1])),
    )


def rhythm_phase(peaks: np.ndarray, n_samples: int, fs: float, substeps: int = 1) -> tuple[np.ndarray, np.ndarray]:
    peaks = np.asarray(peaks, dtype=int)
    if len(peaks) < 2 or np.any(np.diff(peaks) <= 0):
        raise ValueError("At least two strictly increasing R peaks are needed")
    first, last = int(peaks[1] - peaks[0]), int(peaks[-1] - peaks[-2])
    before = max(math.ceil(peaks[0] / first), 0)
    after = max(math.ceil((n_samples - 1 - peaks[-1]) / last), 0)
    bounds = np.concatenate([peaks[0] - first * np.arange(before, 0, -1), peaks, peaks[-1] + last * np.arange(1, after + 1)])
    t = np.arange(2 * (n_samples - 1) * substeps + 1) / (2.0 * substeps)
    k = np.clip(np.searchsorted(bounds, t, side="right") - 1, 0, len(bounds) - 2)
    lengths = (bounds[k + 1] - bounds[k]).astype(np.float64)
    phase = TWO_PI * (k + (t - bounds[k]) / lengths)
    return phase, TWO_PI * fs / lengths[1::2]


def simulate_peaks(
    params: torch.Tensor,
    peaks: np.ndarray,
    n_samples: int,
    settings: GeneratorSettings,
    z_start_mv: torch.Tensor | float = 0.0,
    substeps: int = 1,
    rate_scaled: bool = True,
) -> Recording:
    if settings.baseline_mv != 0 or settings.noise_mv != 0:
        raise ValueError("A recorded rhythm is simulated without baseline wander and noise")
    params = torch.as_tensor(params, dtype=torch.float64)
    theta, a, b = unpack_parameters(params)
    if (b <= 0).any():
        raise ValueError("Width parameters must be strictly positive")
    phase, omega = rhythm_phase(peaks, n_samples, settings.fs, substeps)
    delta = torch.remainder(torch.from_numpy(phase).unsqueeze(-1) - theta.unsqueeze(-2) + math.pi, TWO_PI) - math.pi
    forcing = -(a.unsqueeze(-2) * delta * torch.exp(-(delta**2) / (2.0 * b.unsqueeze(-2) ** 2))).sum(dim=-1)
    scale = torch.from_numpy(omega / OMEGA_REF if rate_scaled else np.ones_like(omega))
    h = 1.0 / (settings.fs * substeps)
    r = h / settings.tau
    q = 1.0 - r + r**2 / 2.0 - r**3 / 6.0 + r**4 / 24.0
    weights = (1.0 - r + r**2 / 2.0 - r**3 / 4.0, 4.0 - 2.0 * r + r**2 / 2.0, 1.0)
    g = (h / 6.0) * scale * (weights[0] * forcing[..., 0:-1:2] + weights[1] * forcing[..., 1::2] + weights[2] * forcing[..., 2::2])
    n_steps = g.shape[-1]
    decay = q ** torch.arange(n_steps + 1, dtype=torch.float64)
    size = 2 * n_steps
    forced = torch.fft.irfft(torch.fft.rfft(g, n=size) * torch.fft.rfft(decay[:-1], n=size), n=size)[..., :n_steps]
    z = torch.cat([torch.zeros_like(forced[..., :1]), forced], dim=-1)
    z_start = torch.as_tensor(z_start_mv, dtype=torch.float64).unsqueeze(-1)
    ecg = settings.mv_per_unit * z + z_start * decay
    return Recording(
        t=torch.arange(n_samples, dtype=torch.float64) / settings.fs,
        ecg=ecg[..., ::substeps],
        phase=torch.from_numpy(np.remainder(phase[:: 2 * substeps] + math.pi, TWO_PI) - math.pi),
        rr=torch.from_numpy(TWO_PI / np.append(omega[::substeps], omega[-1])),
    )


def r_peak_times(recording: Recording, theta_r: float = 0.0) -> np.ndarray:
    t = recording.t.numpy()
    unwrapped = np.unwrap(recording.phase.detach().numpy()) - theta_r
    revolution = np.floor(unwrapped / TWO_PI)
    before = np.nonzero(np.diff(revolution) > 0)[0]
    fraction = (TWO_PI * revolution[before + 1] - unwrapped[before]) / (unwrapped[before + 1] - unwrapped[before])
    return t[before] + fraction * (t[before + 1] - t[before])


def reference_mv_per_unit(params: torch.Tensor, fs: float = 500.0, tau: float = 1.0) -> float:
    settings = GeneratorSettings(fs=fs, tau=tau)
    recording = simulate(params, np.array([0.0]), np.array([1.0]), 10.0, settings)
    beat = recording.ecg[recording.t >= 9.0]
    return (MV_RANGE[1] - MV_RANGE[0]) / float(beat.max() - beat.min())
