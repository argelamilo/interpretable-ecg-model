from __future__ import annotations

import argparse
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import torch

from ecg_representation.config import load_yaml, resolve_path
from ecg_representation.generator import (
    GeneratorSettings,
    HeartRateProcess,
    r_peak_times,
    reference_mv_per_unit,
    rr_series,
    simulate,
)
from ecg_representation.parameters import PARAMETER_GROUPS, WAVES, load_reference_parameters, parameter_index
from ecg_representation.plots import (
    REFERENCE_COLOR,
    SECONDARY_INK,
    SWEEP_CMAP,
    WAVE_COLORS,
    apply_style,
    parameter_label,
    save_figure,
)

CONSTANT_T = np.array([0.0])
SETTLE_S = 8.0
TAUS = (1.0, 0.5, 0.2, 0.1)
MV = "voltage (mV)"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out", default="results/generator")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--theta-shift", type=float, default=0.3)
    p.add_argument("--scale-shift", type=float, default=0.5)
    return p.parse_args()


def settled_beat(params: torch.Tensor, settings: GeneratorSettings, rr: float = 1.0):
    recording = simulate(params, CONSTANT_T, np.array([rr]), SETTLE_S + 2.0, settings)
    peaks = r_peak_times(recording, float(params[parameter_index("theta_R")]))
    peak = peaks[np.searchsorted(peaks, SETTLE_S)]
    window = (recording.t >= peak - rr / 2) & (recording.t < peak + rr / 2)
    return (recording.t[window] - peak).numpy(), recording.ecg[window].numpy()


def beat_figure(params, settings):
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    t, beat = settled_beat(params, settings)
    ax.plot(t, beat, color=REFERENCE_COLOR)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(MV)
    return fig


def recordings_figure(params, settings, process, rng):
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 5.5), gridspec_kw={"hspace": 0.4})
    for ax, duration in zip(axes, (10.0, 50.0)):
        rr_t, rr = rr_series(duration, process, rng)
        recording = simulate(params, rr_t, rr, duration, settings)
        ax.plot(recording.t, recording.ecg, color=REFERENCE_COLOR, lw=0.8)
        ax.set_xlabel("time (s)")
        ax.set_ylabel(MV)
    return fig


def noise_figure(params, settings, process, rng):
    rr_t, rr = rr_series(5.0, process, rng)
    recording = simulate(params, rr_t, rr, 5.0, settings, rng)
    fig, ax = plt.subplots(figsize=(10.0, 3.0))
    ax.plot(recording.t, recording.ecg, color=REFERENCE_COLOR, lw=0.8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(MV)
    return fig


def rr_figure(params, settings, process, rng):
    rr_t, rr = rr_series(20.0, process, rng)
    recording = simulate(params, rr_t, rr, 20.0, settings)
    peaks = r_peak_times(recording, float(params[parameter_index("theta_R")]))
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ax.plot(recording.t, recording.rr, color=REFERENCE_COLOR, label="RR process")
    ax.step(peaks[:-1], np.diff(peaks), where="post", color=SECONDARY_INK, label="RR from R peaks")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("RR interval (s)")
    ax.legend(frameon=False)
    return fig


def variation_figure(params, settings, theta_shift, scale_shift):
    fig, axes = plt.subplots(3, 5, figsize=(12.0, 7.0), gridspec_kw={"hspace": 0.5, "wspace": 0.35})
    levels = (-1.0, 0.0, 1.0)
    for r, group in enumerate(PARAMETER_GROUPS):
        for c, wave in enumerate(WAVES):
            ax = axes[r, c]
            index = parameter_index(f"{group}_{wave}")
            for k, level in enumerate(levels):
                varied = params.clone()
                if group == "theta":
                    varied[index] += level * theta_shift
                else:
                    varied[index] *= 1.0 + level * scale_shift
                t, beat = settled_beat(varied, settings)
                color = REFERENCE_COLOR if level == 0 else SWEEP_CMAP(k / (len(levels) - 1))
                ax.plot(t, beat, color=color, lw=1.4 if level == 0 else 1.1)
            ax.set_title(f"vary {parameter_label(f'{group}_{wave}')}")
            if c == 0:
                ax.set_ylabel(MV)
            if r == 2:
                ax.set_xlabel("time from R peak (s)")
    return fig


def tau_figure(params, settings):
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for k, tau in enumerate(TAUS):
        t, beat = settled_beat(params, replace(settings, tau=tau))
        ax.plot(t, beat, color=SWEEP_CMAP(k / (len(TAUS) - 1)), label=f"τ = {tau:g} s")
    ax.set_xlabel("time from R peak (s)")
    ax.set_ylabel(MV)
    ax.legend(frameon=False)
    return fig


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    gen, hr = cfg["generator"], cfg["heart_rate"]
    params = load_reference_parameters(gen["reference_parameters"]).as_vector(torch.float64)
    clean = GeneratorSettings(fs=float(gen["fs"]), tau=float(gen["tau"]), respiration_hz=float(gen["respiration_hz"]))
    clean = replace(clean, mv_per_unit=reference_mv_per_unit(params, clean.fs, clean.tau))
    with_baseline = replace(clean, baseline_mv=float(gen["baseline_mv"]))
    with_noise = replace(with_baseline, noise_mv=float(gen["noise_mv"]))
    process = HeartRateProcess(**{key: float(value) for key, value in hr.items()})
    rng = np.random.default_rng(args.seed)
    out = resolve_path(args.out)
    apply_style()
    figures = {
        "beat": lambda: beat_figure(params, clean),
        "recordings": lambda: recordings_figure(params, with_baseline, process, rng),
        "noise": lambda: noise_figure(params, with_noise, process, rng),
        "rr": lambda: rr_figure(params, clean, process, rng),
        "parameter_variation": lambda: variation_figure(params, clean, args.theta_shift, args.scale_shift),
        "tau_effect": lambda: tau_figure(params, clean),
    }
    for stem, make in figures.items():
        print(f"Written {save_figure(make(), out / stem)}")


if __name__ == "__main__":
    main()
