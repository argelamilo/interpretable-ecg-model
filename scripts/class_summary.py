from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ecg_representation.config import resolve_path, save_csv
from ecg_representation.fitting import model_leads, parameter_tensors
from ecg_representation.generator import GeneratorSettings, reference_mv_per_unit
from ecg_representation.leads import INDEPENDENT, LEADS
from ecg_representation.parameters import load_reference_parameters
from ecg_representation.plots import REFERENCE_COLOR, WAVE_COLORS, apply_style, save_figure
from ecg_representation.ptbxl import SUPERCLASSES

WAVES = ("P", "Q", "R", "S", "T")
CLASS_COLORS = dict(zip(SUPERCLASSES, WAVE_COLORS.values()))
HEIGHT_LEADS = ("II", "V2")
MAX_RMSE_UV = 100.0
FS = 500.0
RR_S = 1.0
N_BEATS = 10
BEAT_S = (-0.3, 0.7)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--fits", default="results/fits/tau_1")
    p.add_argument("--out", default="results/fits/classes")
    p.add_argument("--tau", type=float, default=1.0)
    return p.parse_args()


def heights_mv(parameters: pd.DataFrame, mv_per_unit: float) -> pd.DataFrame:
    a = parameters[parameters["parameter"].str.startswith("a_")].assign(wave=lambda d: d["parameter"].str[2:])
    b = parameters[parameters["parameter"].str.startswith("b_")].assign(wave=lambda d: d["parameter"].str[2:])
    merged = a.merge(b, on=["ecg_id", "lead", "wave", "class"], suffixes=("_a", "_b"))
    return merged.assign(height_mv=mv_per_unit * merged["value_a"] * merged["value_b"] ** 2 / (2 * np.pi))


def strip(ax, groups: dict[str, np.ndarray], rng: np.random.Generator) -> None:
    for i, (name, values) in enumerate(groups.items()):
        ax.plot(i + rng.uniform(-0.15, 0.15, len(values)), values, "o", ms=3.5, color=CLASS_COLORS[name], alpha=0.8)
        ax.plot([i - 0.3, i + 0.3], [np.median(values)] * 2, color=REFERENCE_COLOR, lw=1.5)
    ax.set_xticks(range(len(groups)), list(groups))


def parameter_figure(parameters: pd.DataFrame, heights: pd.DataFrame):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1 + len(HEIGHT_LEADS), len(WAVES), figsize=(15.0, 8.5))
    for j, wave in enumerate(WAVES):
        theta = parameters[(parameters["lead"] == "shared") & (parameters["parameter"] == f"theta_{wave}")]
        strip(axes[0, j], {c: theta.loc[theta["class"] == c, "value"].to_numpy() for c in SUPERCLASSES}, rng)
        axes[0, j].set_title(f"{wave} timing", loc="left")
        for i, lead in enumerate(HEIGHT_LEADS, 1):
            rows = heights[(heights["lead"] == lead) & (heights["wave"] == wave)]
            strip(axes[i, j], {c: rows.loc[rows["class"] == c, "height_mv"].to_numpy() for c in SUPERCLASSES}, rng)
            axes[i, j].set_title(f"{wave} height, lead {lead}", loc="left")
    axes[0, 0].set_ylabel("θ (rad)")
    for i in range(1, 1 + len(HEIGHT_LEADS)):
        axes[i, 0].set_ylabel("≈ height (mV)")
    fig.suptitle("Fitted parameters per class, one dot per recording, line = median")
    fig.tight_layout()
    return fig


def class_medians(parameters: pd.DataFrame) -> pd.DataFrame:
    medians = parameters.groupby(["class", "lead", "parameter"])["value"].median().rename("value").reset_index()
    counts = parameters.groupby("class")["ecg_id"].nunique().rename("recordings")
    return medians.merge(counts, on="class")


def beat_figure(beats: dict[str, np.ndarray], counts: dict[str, int], t: np.ndarray):
    fig, axes = plt.subplots(3, 4, figsize=(14.0, 7.5), sharex=True)
    for j, name in enumerate(LEADS):
        ax = axes[j % 3, j // 3]
        for label, beat in beats.items():
            ax.plot(t, beat[j], color=CLASS_COLORS[label], lw=1.2, label=f"{label} (n = {counts[label]})")
        ax.set_title(name, loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("mV")
    for ax in axes[-1]:
        ax.set_xlabel("time from R peak (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle(f"Typical beat per class: model run with the class median parameters at {60 / RR_S:.0f} bpm")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return fig


def main() -> None:
    args = parse_args()
    fits_dir, out = resolve_path(args.fits), resolve_path(args.out)
    fits = pd.read_csv(fits_dir / "fits.csv")
    kept = fits[~fits["statements"].str.contains("PVC") & (fits["rmse_uv"] <= MAX_RMSE_UV)]
    parameters = pd.read_csv(fits_dir / "parameters.csv").merge(kept[["ecg_id", "class"]], on="ecg_id")
    mv_per_unit = reference_mv_per_unit(load_reference_parameters().as_vector(torch.float64))
    print(f"{len(kept)} of {len(fits)} fits kept (no PVC, RMSE ≤ {MAX_RMSE_UV:.0f} µV)")

    apply_style()
    heights = heights_mv(parameters, mv_per_unit)
    print(f"Written {save_figure(parameter_figure(parameters, heights), out / 'parameters')}")

    medians = class_medians(parameters)
    print(f"Written {save_csv(medians.to_dict('records'), out / 'class_medians')}")
    settings = GeneratorSettings(fs=FS, tau=args.tau, mv_per_unit=mv_per_unit)
    n = round(N_BEATS * RR_S * FS)
    peaks = np.arange(1, N_BEATS) * round(RR_S * FS)
    middle = int(peaks[len(peaks) // 2])
    s, e = middle + round(BEAT_S[0] * FS), middle + round(BEAT_S[1] * FS)
    beats, counts = {}, {}
    for label in SUPERCLASSES:
        rows = medians[medians["class"] == label]
        theta, a, b, _ = parameter_tensors(rows)
        with torch.no_grad():
            beats[label] = model_leads(theta, a, b, torch.zeros(len(INDEPENDENT), dtype=torch.float64), peaks, n, settings)[:, s:e].numpy()
        counts[label] = int(rows["recordings"].iloc[0])
    t = (np.arange(s, e) - middle) / FS
    print(f"Written {save_figure(beat_figure(beats, counts, t), out / 'typical_beats')}")

    shared = medians[medians["lead"] == "shared"].pivot(index="class", columns="parameter", values="value").loc[list(SUPERCLASSES)]
    print("Median timing θ per class (rad):")
    print(shared[[f"theta_{w}" for w in WAVES]].round(3).to_string())
    print("Median ≈ height per class (mV):")
    median_heights = heights.groupby(["class", "lead", "wave"])["height_mv"].median().unstack("wave")[list(WAVES)]
    print(median_heights.loc[[(c, lead) for c in SUPERCLASSES for lead in HEIGHT_LEADS]].round(2).to_string())


if __name__ == "__main__":
    main()
