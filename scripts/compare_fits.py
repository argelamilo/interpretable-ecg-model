from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ecg_representation.config import resolve_path, save_csv
from ecg_representation.fitting import model_leads, parameter_tensors, target_leads
from ecg_representation.generator import GeneratorSettings, reference_mv_per_unit
from ecg_representation.leads import LEADS
from ecg_representation.parameters import load_reference_parameters
from ecg_representation.plots import REFERENCE_COLOR, WAVE_COLORS, apply_style, save_figure
from ecg_representation.ptbxl import FIT_MARGIN_S, fit_window, load_metadata, load_recording, screen_recording

RUNS = (
    ("τ = 1 s", "tau_1", 1.0, WAVE_COLORS["Q"]),
    ("τ = 0.3 s", "tau_0.3", 0.3, WAVE_COLORS["P"]),
    ("τ = 0.1 s", "tau_0.1", 0.1, WAVE_COLORS["R"]),
    ("τ = 1 s, timing per lead", "tau_1_per_lead_theta", 1.0, WAVE_COLORS["T"]),
    ("τ = 1 s, loss per segment", "tau_1_segment_loss", 1.0, WAVE_COLORS["S"]),
)
BEAT_OFFSET_S = 0.3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/ptbxl")
    p.add_argument("--fits", default="results/fits")
    p.add_argument("--out", default="results/fits/comparison")
    return p.parse_args()


def middle_beat(peaks: np.ndarray, window: tuple[int, int]) -> int:
    start, stop = window
    inside = [k for k in range(len(peaks) - 1) if peaks[k] >= start and peaks[k + 1] < stop]
    return min(inside, key=lambda k: abs(peaks[k] - (start + stop) / 2))


def beat_figure(title: str, target: torch.Tensor, fitted: dict[str, tuple[torch.Tensor, float, str]], peaks, k: int, fs: float):
    offset = round(BEAT_OFFSET_S * fs)
    s, e = int(peaks[k]) - offset, int(peaks[k + 1]) - offset
    t = (np.arange(s, e) - peaks[k]) / fs
    fig, axes = plt.subplots(3, 4, figsize=(14.0, 7.5), sharex=True)
    for j, name in enumerate(LEADS):
        ax = axes[j % 3, j // 3]
        ax.plot(t, target[j, s:e].numpy(), color=REFERENCE_COLOR, lw=1.2, label="recording")
        for label, (leads, rmse, color) in fitted.items():
            ax.plot(t, leads[j, s:e].numpy(), color=color, lw=1.0, label=f"{label} ({rmse:.0f} µV)")
        ax.set_title(name, loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("mV")
    for ax in axes[-1]:
        ax.set_xlabel("time from R peak (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return fig


def rmse_figure(table: pd.DataFrame):
    records = list(dict.fromkeys(table["record"]))
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    runs = [r for r in RUNS if r[0] in set(table["variant"])]
    for i, (label, _, _, color) in enumerate(runs):
        rows = table[table["variant"] == label].set_index("record").loc[records]
        x = np.arange(len(records)) + (i - (len(runs) - 1) / 2) * 0.12
        ax.plot(x, rows["rmse_uv"], "o", ms=7, color=color, label=label)
    ax.set_xticks(np.arange(len(records)), records)
    ax.set_ylabel("RMSE over 12 leads in the window (µV)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    return fig


def main() -> None:
    args = parse_args()
    root, fits, out = resolve_path(args.root), resolve_path(args.fits), resolve_path(args.out)
    mv_per_unit = reference_mv_per_unit(load_reference_parameters().as_vector(torch.float64))
    runs = [r for r in RUNS if (fits / r[1] / "parameters.csv").exists()]
    parameters = {label: pd.read_csv(fits / directory / "parameters.csv") for label, directory, _, _ in runs}
    ids = sorted(set.intersection(*(set(p["ecg_id"]) for p in parameters.values())))
    labels = pd.read_csv(fits / runs[0][1] / "fits.csv").set_index("ecg_id")
    by_id = load_metadata(root).set_index("ecg_id")

    apply_style()
    rows = []
    for ecg_id in ids:
        signal, fs = load_recording(root, by_id.loc[ecg_id, "filename"])
        peaks, _ = screen_recording(signal, fs)
        target = target_leads(signal, fs)
        n = target.shape[-1]
        window = fit_window(peaks, n, fs, FIT_MARGIN_S)
        start, stop = window
        record = f"{labels.loc[ecg_id, 'class']} {ecg_id}"
        fitted = {}
        for label, _, tau, color in runs:
            frame = parameters[label]
            theta, a, b, z_start = parameter_tensors(frame[frame["ecg_id"] == ecg_id])
            settings = GeneratorSettings(fs=fs, tau=tau, mv_per_unit=mv_per_unit)
            with torch.no_grad():
                leads = model_leads(theta, a, b, z_start, peaks, n, settings)
            errors = 1000.0 * (leads - target)[..., start:stop].pow(2).mean(-1).sqrt().numpy()
            overall = float(np.sqrt(np.mean(errors**2)))
            fitted[label] = (leads, overall, color)
            rows.append({"ecg_id": ecg_id, "record": record, "variant": label, "rmse_uv": overall}
                        | {f"rmse_{name}_uv": float(e) for name, e in zip(LEADS, errors)})
        title = f"ecg_id {ecg_id} ({labels.loc[ecg_id, 'class']}): {labels.loc[ecg_id, 'statements']}. One beat; RMSE over the fit window"
        figure = beat_figure(title, target, fitted, peaks, middle_beat(peaks, window), fs)
        print(f"Written {save_figure(figure, out / 'beats' / record.replace(' ', '_'))}")

    table = pd.DataFrame(rows)
    print(f"Written {save_csv(rows, out / 'comparison')}")
    print(f"Written {save_figure(rmse_figure(table), out / 'rmse')}")
    print("RMSE over 12 leads (µV):")
    print(table.pivot(index="record", columns="variant", values="rmse_uv")[[r[0] for r in runs]].round(1).to_string())


if __name__ == "__main__":
    main()
