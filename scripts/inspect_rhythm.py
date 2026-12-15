from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ecg_representation.config import resolve_path, save_csv
from ecg_representation.generator import GeneratorSettings, r_peak_times, reference_mv_per_unit, simulate_peaks, simulate_rhythm
from ecg_representation.leads import LEADS
from ecg_representation.parameters import load_reference_parameters
from ecg_representation.plots import REFERENCE_COLOR, SWEEP_CMAP, WAVE_COLORS, apply_style, save_figure
from ecg_representation.ptbxl import flat_tail_start, highpass, load_metadata, load_recording, screen_recording

TAUS = (1.0, 0.5, 0.2, 0.1)
NARROW_FACTOR = 0.3
STEP_RR_S = (0.25, 0.8)
STEP_DURATION_S = 3.0
SUBSTEPS = (1, 2, 4, 8)
LOOP_WARMUP_S = 2.0
PHASE_TOLERANCE_MS = 0.2
STEP_TOLERANCE_UV = 5.0
AGREEMENT_TOLERANCE_UV = 0.1
EXTRA_IDS = (16151, 6483)
EXAMPLE_LEADS = ("II", "V2")
SCALING_RECORD = ("most irregular rhythm", "II")
N_LEADS = 8


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/ptbxl")
    p.add_argument("--roles", default="results/ptbxl/inspection/records.csv")
    p.add_argument("--out", default="results/generator/rhythm")
    return p.parse_args()


def max_uv(x: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    return 1000.0 * (x - y).abs().amax(dim=-1).numpy()


def phase_errors_ms(recording, peaks: np.ndarray, fs: float) -> np.ndarray:
    crossings = r_peak_times(recording)
    return np.array([1000.0 * np.min(np.abs(crossings - p / fs)) for p in peaks])


def agreement_rows(params: torch.Tensor, mv_per_unit: float, example: dict) -> list[dict]:
    peaks, n, fs = example["peaks"], example["signal"].shape[1], example["fs"]
    rows = []
    for tau in TAUS:
        settings = GeneratorSettings(fs=fs, tau=tau, mv_per_unit=mv_per_unit)
        loop = simulate_rhythm(params, peaks, n, settings, warmup_s=LOOP_WARMUP_S).ecg
        fast = simulate_peaks(params, peaks, n, settings, z_start_mv=float(loop[0]), rate_scaled=False).ecg
        rows.append({"ecg_id": example["ecg_id"], "tau": tau, "max_difference_uv": float(max_uv(fast, loop))})
    return rows


def step_size_rows(params: torch.Tensor, mv_per_unit: float) -> list[dict]:
    narrow = params.clone()
    narrow[10:] *= NARROW_FACTOR
    batch = torch.stack([params, narrow])
    fs = 500.0
    n = int(STEP_DURATION_S * fs)
    rows = []
    for rr in STEP_RR_S:
        peaks = np.arange(int(0.1 * fs), n + int(rr * fs), int(round(rr * fs)))
        for tau in TAUS:
            settings = GeneratorSettings(fs=fs, tau=tau, mv_per_unit=mv_per_unit)
            ecg = {s: simulate_peaks(batch, peaks, n, settings, substeps=s).ecg for s in SUBSTEPS}
            for s in SUBSTEPS[:-1]:
                errors = max_uv(ecg[s], ecg[SUBSTEPS[-1]])
                for widths, error, b_r in zip(("reference", "narrowest"), errors, batch[:, 12].numpy()):
                    rows.append(
                        {
                            "rr_s": rr,
                            "tau": tau,
                            "widths": widths,
                            "sigma_r_ms": 1000.0 * b_r * rr / (2 * np.pi),
                            "step_ms": 1000.0 / (fs * s),
                            "max_error_uv": float(error),
                        }
                    )
    return rows


def runtime_row(params: torch.Tensor, mv_per_unit: float, peaks: np.ndarray, n: int, fs: float) -> dict:
    theta = params[:5].clone().requires_grad_(True)
    gains = torch.linspace(-1.0, 1.5, N_LEADS, dtype=torch.float64)[:, None]
    a = (gains * params[5:10]).requires_grad_(True)
    b = params[10:].expand(N_LEADS, -1).clone().requires_grad_(True)
    z_start = torch.zeros(N_LEADS, dtype=torch.float64, requires_grad=True)
    settings = GeneratorSettings(fs=fs, mv_per_unit=mv_per_unit)
    start = time.perf_counter()
    ecg = simulate_peaks(torch.cat([theta.expand(N_LEADS, -1), a, b], dim=-1), peaks, n, settings, z_start_mv=z_start).ecg
    forward = time.perf_counter() - start
    start = time.perf_counter()
    ecg.pow(2).sum().backward()
    backward = time.perf_counter() - start
    return {"leads": N_LEADS, "samples": n, "steps": n - 1, "forward_s": forward, "backward_s": backward}


def _overlay(ax, real: np.ndarray, model: np.ndarray, fs: float, color: str, label: str) -> float:
    model = highpass(model, fs)
    scale = float(real @ model / (model @ model))
    ax.plot(np.arange(len(model)) / fs, scale * model, color=color, lw=0.8, label=label)
    return scale


def examples_figure(examples: list[dict]):
    fig, axes = plt.subplots(len(examples), len(EXAMPLE_LEADS), figsize=(16.0, 2.4 * len(examples)), squeeze=False)
    for row, example in zip(axes, examples):
        fs, end, peaks = example["fs"], example["end"], example["peaks"]
        for ax, name in zip(row, EXAMPLE_LEADS):
            real = highpass(example["signal"][LEADS.index(name), :end], fs)
            for p in peaks:
                ax.axvline(p / fs, color=WAVE_COLORS["R"], lw=0.5, alpha=0.5)
            ax.plot(np.arange(end) / fs, real, color=REFERENCE_COLOR, lw=0.7, label="recording (0.5 Hz high-pass)")
            scale = _overlay(ax, real, example["model"][:end], fs, WAVE_COLORS["Q"], "reference beat on the recorded rhythm")
            ax.set_title(f"ecg_id {example['ecg_id']} ({example['role']}), {name}, scale {scale:+.2f}, not fitted", loc="left", fontsize=9)
            ax.set_ylabel("mV")
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    axes[0, 0].legend(frameon=False, fontsize=7, loc="upper right")
    return fig


def rate_scaling_figure(example: dict, lead: str, unscaled: np.ndarray, scaled: np.ndarray):
    fs, end, peaks = example["fs"], example["end"], example["peaks"]
    real = highpass(example["signal"][LEADS.index(lead), :end], fs)
    fig, axes = plt.subplots(2, 1, figsize=(16.0, 5.5), sharex=True, sharey=True)
    for ax, model, title in ((axes[0], unscaled, "forcing as in the paper"), (axes[1], scaled, "forcing × ω/ω_ref")):
        for p in peaks:
            ax.axvline(p / fs, color=WAVE_COLORS["R"], lw=0.5, alpha=0.5)
        ax.plot(np.arange(end) / fs, real, color=REFERENCE_COLOR, lw=0.7, label="recording (0.5 Hz high-pass)")
        scale = _overlay(ax, real, model[:end], fs, WAVE_COLORS["Q"], "reference beat on the recorded rhythm")
        ax.set_title(f"ecg_id {example['ecg_id']}, {lead}, {title}, scale {scale:+.2f}, not fitted", loc="left", fontsize=9)
        ax.set_ylabel("mV")
    axes[-1].set_xlabel("time (s)")
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    return fig


def step_size_figure(table: pd.DataFrame):
    fig, axes = plt.subplots(1, len(STEP_RR_S), figsize=(12.0, 4.5), sharey=True)
    for ax, rr in zip(axes, STEP_RR_S):
        for k, tau in enumerate(TAUS):
            for widths, style in (("reference", "-"), ("narrowest", "--")):
                part = table[(table["rr_s"] == rr) & (table["tau"] == tau) & (table["widths"] == widths)]
                ax.loglog(part["step_ms"], part["max_error_uv"].clip(lower=1e-9), style, marker="o", ms=3,
                          color=SWEEP_CMAP(k / (len(TAUS) - 1)), label=f"τ = {tau:g} s, {widths} widths")
        ax.axhline(STEP_TOLERANCE_UV, color=REFERENCE_COLOR, lw=0.8, ls=":")
        ax.set_title(f"RR = {rr:g} s", loc="left")
        ax.set_xlabel("integration step (ms)")
    axes[0].set_ylabel("max error against 0.25 ms step (µV)")
    axes[-1].legend(frameon=False, fontsize=7)
    return fig


def main() -> None:
    args = parse_args()
    root = resolve_path(args.root)
    out = resolve_path(args.out)
    params = load_reference_parameters().as_vector(torch.float64)
    mv_per_unit = reference_mv_per_unit(params)
    roles = pd.read_csv(resolve_path(args.roles))
    roles = roles[roles["role"].str.startswith("trial:")]
    chosen = list(zip(roles["ecg_id"].astype(int), roles["role"].str.removeprefix("trial: ")))
    chosen += [(e, "extra") for e in EXTRA_IDS if e not in roles["ecg_id"].tolist()]
    by_id = load_metadata(root).set_index("ecg_id")

    phase_rows, examples = [], []
    for ecg_id, role in chosen:
        signal, fs = load_recording(root, by_id.loc[ecg_id, "filename"])
        peaks, screening = screen_recording(signal, fs)
        if screening["reason"] is not None:
            print(f"ecg_id {ecg_id} excluded: {screening['reason']}")
            continue
        n = signal.shape[1]
        recording = simulate_peaks(params, peaks, n, GeneratorSettings(fs=fs, mv_per_unit=mv_per_unit))
        errors = phase_errors_ms(recording, peaks, fs)
        phase_rows.append(
            {
                "ecg_id": ecg_id,
                "role": role,
                "n_peaks": len(peaks),
                "hr_mean": screening["hr_mean"],
                "rr_min": screening["rr_min"],
                "rr_max": screening["rr_max"],
                "max_error_ms": float(errors.max()),
                "median_error_ms": float(np.median(errors)),
            }
        )
        examples.append(
            {"ecg_id": ecg_id, "role": role, "signal": signal, "fs": fs, "peaks": peaks, "end": flat_tail_start(signal), "model": recording.ecg.numpy()}
        )
    phase = pd.DataFrame(phase_rows)
    print(f"Written {save_csv(phase_rows, out / 'phase_error')}")
    print(phase.to_string(index=False))
    print(f"Largest phase error {phase['max_error_ms'].max():.2e} ms (tolerance {PHASE_TOLERANCE_MS} ms)")

    with torch.no_grad():
        agreement = pd.DataFrame([row for example in examples for row in agreement_rows(params, mv_per_unit, example)])
    print(f"Written {save_csv(agreement.to_dict('records'), out / 'agreement')}")
    print("Vectorized solver against the RK4 loop, max difference (µV):")
    print(agreement.pivot_table(index="ecg_id", columns="tau", values="max_difference_uv").to_string())
    print(f"Largest difference {agreement['max_difference_uv'].max():.2e} µV (tolerance {AGREEMENT_TOLERANCE_UV} µV)")

    step = pd.DataFrame(step_size_rows(params, mv_per_unit))
    print(f"Written {save_csv(step.to_dict('records'), out / 'step_size')}")
    print("Error of the 2 ms step against a 0.25 ms step (µV):")
    print(step[step["step_ms"] == 2.0].pivot_table(index=["rr_s", "widths", "sigma_r_ms"], columns="tau", values="max_error_uv").to_string())

    median = next((x for x in examples if x["role"] == "median heart rate"), examples[0])
    runtime = runtime_row(params, mv_per_unit, median["peaks"], median["signal"].shape[1], median["fs"])
    print(f"Written {save_csv([runtime], out / 'runtime')}")
    print(f"Runtime, {N_LEADS} leads, {runtime['steps']} steps: forward {runtime['forward_s']:.3f} s, backward {runtime['backward_s']:.3f} s")

    apply_style()
    print(f"Written {save_figure(examples_figure(examples), out / 'rhythm_examples')}")
    print(f"Written {save_figure(step_size_figure(step), out / 'step_size')}")
    irregular = next((x for x in examples if x["role"] == SCALING_RECORD[0]), None)
    if irregular is not None:
        settings = GeneratorSettings(fs=irregular["fs"], mv_per_unit=mv_per_unit)
        n = irregular["signal"].shape[1]
        unscaled = simulate_peaks(params, irregular["peaks"], n, settings, rate_scaled=False).ecg.numpy()
        figure = rate_scaling_figure(irregular, SCALING_RECORD[1], unscaled, irregular["model"])
        print(f"Written {save_figure(figure, out / 'rate_scaling')}")


if __name__ == "__main__":
    main()
