from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ecg_representation.config import resolve_path, save_csv
from ecg_representation.generator import GeneratorSettings, reference_mv_per_unit, simulate_peaks
from ecg_representation.parameters import load_reference_parameters
from ecg_representation.plots import REFERENCE_COLOR, WAVE_COLORS, apply_style, save_figure
from ecg_representation.ptbxl import FIT_MARGIN_S, fit_window, flat_tail_start, highpass, load_metadata, load_recording, screen_recording

GUESS_FACTORS = (0.8, 1.2)
TOLERANCE_UV = 30.0
DISTANCE_STEP_S = 0.01
MAX_DISTANCE_S = 1.5
PERCENTILE = 95
CANDIDATES = {"A": "filter the whole recording, then cut the window", "B": "cut the window, then filter"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/ptbxl")
    p.add_argument("--records", default="results/ptbxl/inspection/peaks.csv")
    p.add_argument("--out", default="results/ptbxl/edges")
    return p.parse_args()


def distances() -> np.ndarray:
    return np.arange(round(MAX_DISTANCE_S / DISTANCE_STEP_S) + 1) * DISTANCE_STEP_S


def worst_beyond(deviation_uv: np.ndarray, fs: float) -> np.ndarray:
    worst = np.abs(deviation_uv).reshape(-1, deviation_uv.shape[-1]).max(axis=0)
    index = np.arange(len(worst))
    from_edge = np.minimum(index, index[::-1]) / fs
    return np.array([worst[from_edge >= d - 1e-9].max() if np.any(from_edge >= d - 1e-9) else np.nan for d in distances()])


def model_leakage_uv(params: torch.Tensor, peaks: np.ndarray, end: int, fs: float, mv_per_unit: float) -> np.ndarray:
    settings = GeneratorSettings(fs=fs, mv_per_unit=mv_per_unit)
    start, stop = fit_window(peaks, end)
    t = np.arange(end) / fs
    base = simulate_peaks(params, peaks, end, settings).ecg.numpy()
    first, last = peaks[1] - peaks[0], peaks[-1] - peaks[-2]
    deviations = []
    for factor in GUESS_FACTORS:
        guessed = np.concatenate([[peaks[0] - round(factor * first)], peaks, [peaks[-1] + round(factor * last)]])
        other = simulate_peaks(params, guessed, end, settings).ecg.numpy()
        other = other - (other[start] - base[start]) * np.exp(-(t - t[start]) / settings.tau)
        deviations.append(1000.0 * (highpass(other, fs) - highpass(base, fs))[start:stop])
    return np.stack(deviations)


def data_deviation_uv(signal: np.ndarray, peaks: np.ndarray, end: int, fs: float) -> np.ndarray:
    start, stop = fit_window(peaks, end)
    return 1000.0 * (highpass(signal[:, start:stop], fs) - highpass(signal[:, :end], fs)[:, start:stop])


def margin(curve: np.ndarray, fs: float) -> float:
    below = np.flatnonzero(curve < TOLERANCE_UV)
    return float(distances()[below[0]]) if len(below) else np.nan


def edges_figure(table: pd.DataFrame, margins: dict[str, float]):
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    for name, color in zip(CANDIDATES, (WAVE_COLORS["Q"], WAVE_COLORS["T"])):
        ax.semilogy(table["distance_s"], table[f"{name}_p{PERCENTILE}"].clip(lower=1e-3), color=color, lw=1.4,
                    label=f"{name}: {CANDIDATES[name]}, {PERCENTILE}th percentile")
        ax.semilogy(table["distance_s"], table[f"{name}_median"].clip(lower=1e-3), color=color, lw=1.0, ls="--", label=f"{name}: median")
        if np.isfinite(margins[name]):
            ax.axvline(margins[name], color=color, lw=0.8, ls=":")
    ax.axhline(TOLERANCE_UV, color=REFERENCE_COLOR, lw=0.8, ls=":")
    ax.set_xlabel("margin from the window edges (s)")
    ax.set_ylabel("largest deviation beyond the margin (µV)")
    ax.legend(frameon=False, fontsize=7)
    return fig


def main() -> None:
    args = parse_args()
    root = resolve_path(args.root)
    out = resolve_path(args.out)
    params = load_reference_parameters().as_vector(torch.float64)
    mv_per_unit = reference_mv_per_unit(params)
    ids = pd.read_csv(resolve_path(args.records))["ecg_id"].astype(int).tolist()
    by_id = load_metadata(root).set_index("ecg_id")

    curves = {name: [] for name in CANDIDATES}
    windows = []
    fs = None
    for ecg_id in ids:
        signal, fs = load_recording(root, by_id.loc[ecg_id, "filename"])
        peaks, screening = screen_recording(signal, fs)
        if screening["reason"] is not None:
            print(f"ecg_id {ecg_id} excluded: {screening['reason']}")
            continue
        end = flat_tail_start(signal)
        curves["A"].append(worst_beyond(model_leakage_uv(params, peaks, end, fs, mv_per_unit), fs))
        curves["B"].append(worst_beyond(data_deviation_uv(signal, peaks, end, fs), fs))
        windows.append((fit_window(peaks, end), peaks))

    table = pd.DataFrame({"distance_s": distances()})
    for name, rows in curves.items():
        rows = np.stack(rows)
        table[f"{name}_median"] = np.nanmedian(rows, axis=0)
        table[f"{name}_p{PERCENTILE}"] = np.nanpercentile(rows, PERCENTILE, axis=0)
        table[f"{name}_max"] = np.nanmax(rows, axis=0)
    print(f"Written {save_csv(table.to_dict('records'), out / 'edges')}")
    margins = {name: margin(table[f"{name}_p{PERCENTILE}"].to_numpy(), fs) for name in CANDIDATES}
    for name in CANDIDATES:
        at_zero = table.loc[0, f"{name}_p{PERCENTILE}"]
        print(f"{name} ({CANDIDATES[name]}): {PERCENTILE}th percentile {at_zero:.1f} µV without margin, below {TOLERANCE_UV:g} µV from " + (f"{margins[name]:.2f} s" if np.isfinite(margins[name]) else f"beyond {MAX_DISTANCE_S:g} s"))

    kept_s, kept_beats = [], []
    for (start, stop), peaks in windows:
        m = round(FIT_MARGIN_S * fs)
        kept_s.append((stop - start - 2 * m) / fs)
        kept_beats.append(int(np.sum((peaks >= start + m) & (peaks < stop - m))))
    print(f"Margin used for fitting: {FIT_MARGIN_S:.2f} s with A ({CANDIDATES['A']})")
    print(f"Kept for fitting over {len(windows)} recordings: median {np.median(kept_s):.2f} s (minimum {np.min(kept_s):.2f} s), "
          f"median {np.median(kept_beats):.0f} R peaks (minimum {np.min(kept_beats)})")

    apply_style()
    print(f"Written {save_figure(edges_figure(table, margins), out / 'edges')}")


if __name__ == "__main__":
    main()
