"""Figures of the generated beats and of the parameter recovery."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from ecg_representation.leads import LEADS
from ecg_representation.parameters import PARAMETER_GROUPS, WAVES

WAVE_COLORS: dict[str, str] = {"P": "#2a78d6", "Q": "#eb6834", "R": "#1baf7a", "S": "#eda100", "T": "#e87ba4"}
REFERENCE_COLOR = "#0b0b0b"
SECONDARY_INK = "#52514e"
GRID_COLOR = "#e1e0d9"
SWEEP_CMAP = LinearSegmentedColormap.from_list("sweep", ["#1c5cab", "#86b6ef", "#c3c2b7", "#f0a09f", "#b42d2c"])

ECG_LAYOUT = (("I", "aVR", "V1", "V4"), ("II", "aVL", "V2", "V5"), ("III", "aVF", "V3", "V6"))
RHYTHM_LEAD = "II"
ECG_DURATION_S = 10.0
COLUMN_S = 2.5
MV_PER_S = 0.4
ECG_WIDTH_IN = 16.0
PAPER_MINOR = "#f7d9d9"
PAPER_MAJOR = "#e6a1a1"
SHADE_COLOR = "#9a9993"
GAP_MV = 1.5

INPUT_COLOR = WAVE_COLORS["P"]
DECODED_COLOR = WAVE_COLORS["Q"]
OVERLAY_WIDTH = 1.6

Y_LABEL = "z (model units)"
T_LABEL = "time from phase origin (s)"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#898781",
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.5,
        }
    )


def save_figure(fig: Figure, path_stem: str | Path) -> Path:
    """Save ``fig`` as ``<path_stem>.png`` and close it."""
    path = Path(path_stem).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def parameter_label(name: str) -> str:
    """LaTeX label of a parameter name such as ``theta_R`` or ``b_T``."""
    group, wave = name.split("_")
    symbol = r"\theta" if group == "theta" else group
    return f"${symbol}_{wave}$"


def _panel_grid(n: int, ncols: int = 5, width: float = 2.4, height: float = 2.2) -> tuple[Figure, np.ndarray]:
    ncols = max(1, min(ncols, n))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(width * ncols, height * nrows), squeeze=False, gridspec_kw={"hspace": 0.7, "wspace": 0.5}
    )
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def plot_reference_beat(
    phase: np.ndarray, beat: np.ndarray, omega: float, theta_events: Sequence[float], title: str
) -> Figure:
    """One beat with the event positions theta_i marked."""
    t = phase / omega
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    ax.plot(t, beat, color=REFERENCE_COLOR)
    for wave, theta in zip(WAVES, theta_events):
        y = float(np.interp(theta, phase, beat))
        ax.plot(theta / omega, y, "o", ms=6, color=WAVE_COLORS[wave], mec="white", mew=1.2, zorder=3)
        ax.annotate(
            parameter_label(f"theta_{wave}"), (theta / omega, y), xytext=(0, 8 if y >= 0 else -14),
            textcoords="offset points", ha="center", fontsize=8, color=SECONDARY_INK,
        )
    ax.set_xlabel(T_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.set_xlim(t.min(), t.max())
    ax.set_title(title)
    return fig


def plot_parameter_sweeps(
    phase: np.ndarray,
    omega: float,
    reference_beat: np.ndarray,
    sweeps: Mapping[str, np.ndarray],
    range_labels: Mapping[str, str],
    theta_events: Sequence[float],
    widths: Sequence[float],
) -> Figure:
    """3 x 5 grid of beats with one parameter varied from its lowest to its highest value."""
    t = phase / omega
    fig, axes = plt.subplots(3, 5, figsize=(11.5, 6.6), gridspec_kw={"hspace": 0.45, "wspace": 0.38})
    for r, group in enumerate(PARAMETER_GROUPS):
        for c, wave in enumerate(WAVES):
            ax = axes[r, c]
            beats = np.asarray(sweeps[f"{group}_{wave}"])
            for k, beat in enumerate(beats):
                ax.plot(t, beat, color=SWEEP_CMAP(k / max(1, len(beats) - 1)), lw=1.2)
            ax.plot(t, reference_beat, color=REFERENCE_COLOR, lw=1.0, ls="--", label="reference")
            half = 3.5 * widths[c] + 0.25
            ax.set_xlim((theta_events[c] - half) / omega, (theta_events[c] + half) / omega)
            ax.set_title(f"vary {parameter_label(f'{group}_{wave}')}")
            if c == 0:
                ax.set_ylabel(f"{Y_LABEL}\n[{group}: {range_labels[group]}]", fontsize=8)
            if r == 2:
                ax.set_xlabel(T_LABEL, fontsize=8)
    sm = plt.cm.ScalarMappable(cmap=SWEEP_CMAP, norm=plt.Normalize(-1, 1))
    cbar = fig.colorbar(sm, ax=axes, location="right", fraction=0.015, pad=0.02)
    cbar.set_ticks([-1, 0, 1])
    cbar.set_ticklabels(["lowest", "reference", "highest"])
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=7)
    return fig


def plot_rr_effect(phase: np.ndarray, rr_values: Sequence[float], beats: np.ndarray) -> Figure:
    fig, (ax_t, ax_p) = plt.subplots(1, 2, figsize=(11.0, 3.4), gridspec_kw={"wspace": 0.25})
    for k, (rr, beat) in enumerate(zip(rr_values, beats)):
        color = SWEEP_CMAP(k / max(1, len(rr_values) - 1))
        ax_t.plot(phase * rr / (2 * math.pi), beat, color=color, label=f"RR = {rr:g} s")
        ax_p.plot(phase, beat, color=color)
    ax_t.set_xlabel(T_LABEL)
    ax_t.set_ylabel(Y_LABEL)
    ax_t.set_title("reference parameters against time")
    ax_t.legend(loc="upper left", frameon=False)
    ax_p.set_xlabel("phase (rad)")
    ax_p.set_xlim(-math.pi, math.pi)
    ax_p.set_title("reference parameters against phase")
    return fig


def _group_positions(names: Sequence[str]) -> np.ndarray:
    groups = [name.split("_")[0] for name in names]
    x, position, previous = [], 0.0, groups[0]
    for group in groups:
        position += 1.0 if group == previous else 1.8
        previous = group
        x.append(position)
    return np.array(x)


def plot_recovery(
    names: Sequence[str], truth: np.ndarray, estimate: np.ndarray, r2: Mapping[str, float] | None = None
) -> Figure:
    """Predicted against true value, one panel per parameter (dashed: identity)."""
    fig, axes = _panel_grid(len(names))
    for j, (ax, name) in enumerate(zip(axes, names)):
        lo, hi = float(min(truth[:, j].min(), estimate[:, j].min())), float(max(truth[:, j].max(), estimate[:, j].max()))
        ax.plot([lo, hi], [lo, hi], color=REFERENCE_COLOR, lw=0.8, ls="--")
        ax.scatter(truth[:, j], estimate[:, j], s=2, alpha=0.3, color=WAVE_COLORS[name.split("_")[1]], linewidths=0, rasterized=True)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(parameter_label(name) if r2 is None else f"{parameter_label(name)}  $R^2$ = {r2[name]:.3f}")
        ax.set_xlabel("true", fontsize=7)
        ax.set_ylabel("predicted", fontsize=7)
    return fig


def plot_training_history(history: Sequence[Mapping[str, float]]) -> Figure:
    """Reconstruction RMSE and KL term per epoch (training and validation)."""
    epochs = [record["epoch"] for record in history]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.0))
    for ax, key, label in ((axes[0], "rmse", "reconstruction RMSE (model units)"), (axes[1], "kl", "KL term (nats)")):
        ax.plot(epochs, [record[f"train_{key}"] for record in history], color=WAVE_COLORS["P"], label="train")
        ax.plot(epochs, [record[f"val_{key}"] for record in history], color=WAVE_COLORS["Q"], label="validation")
        ax.set_xlabel("epoch")
        ax.set_ylabel(label)
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False)
    return fig


def plot_metric_by_parameter(
    names: Sequence[str],
    values: np.ndarray,
    ylabel: str = "$R^2$",
    thresholds: Sequence[float] = (0.5, 0.9),
    ylim: tuple[float, float] | None = None,
) -> Figure:
    """Bars of the seed mean with the seed standard deviation as error bars and one dot per seed; ``values`` is ``(n_seeds, n)``."""
    values = np.asarray(values, dtype=float)
    x = _group_positions(names)
    mean = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
    fig, ax = plt.subplots(figsize=(9.0, 3.2))
    ax.bar(x, mean, width=0.75, color=[WAVE_COLORS[name.split("_")[1]] for name in names], yerr=sd, ecolor=REFERENCE_COLOR, capsize=2)
    for row in values:
        ax.scatter(x, row, s=7, color=REFERENCE_COLOR, zorder=3)
    for level in thresholds:
        ax.axhline(level, color=SECONDARY_INK, lw=0.7, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([parameter_label(name) for name in names])
    ax.set_ylim(*(ylim or (min(0.0, float(values.min())) - 0.05, 1.02)))
    ax.set_ylabel(ylabel)
    return fig


def plot_refinement(
    steps: Sequence[int],
    rmse: np.ndarray,
    floor: float,
    names: Sequence[str],
    before: np.ndarray,
    after: np.ndarray,
) -> Figure:
    """Median reconstruction RMSE against refinement step (one line per seed, dotted: decoder against the data) and mean absolute normalised error of every parameter before and after."""
    fig, (ax_rmse, ax_error) = plt.subplots(1, 2, figsize=(11.0, 3.2), gridspec_kw={"width_ratios": [1, 2]})
    for seed_rmse in rmse:
        ax_rmse.plot(steps, seed_rmse, color=WAVE_COLORS["P"], lw=1.0)
    ax_rmse.axhline(floor, color=SECONDARY_INK, lw=0.7, ls=":")
    ax_rmse.set_yscale("log")
    ax_rmse.set_xlabel("refinement step")
    ax_rmse.set_ylabel("median reconstruction RMSE")
    x = np.arange(len(names))
    ax_error.bar(x - 0.2, before.mean(axis=0), width=0.4, color=SECONDARY_INK, alpha=0.45, label="encoder output")
    ax_error.bar(x + 0.2, after.mean(axis=0), width=0.4, color=[WAVE_COLORS[name.split("_")[1]] for name in names], label="after refinement")
    ax_error.set_xticks(x)
    ax_error.set_xticklabels([parameter_label(name) for name in names])
    ax_error.set_ylabel("mean |normalised error|")
    ax_error.legend(frameon=False)
    return fig


def plot_split_beats(phase: np.ndarray, beats: Mapping[str, np.ndarray]) -> Figure:
    fig, axes = plt.subplots(1, len(beats), figsize=(3.6 * len(beats), 3.2), sharey=True, squeeze=False)
    for ax, (split, split_beats) in zip(axes[0], beats.items()):
        for beat in split_beats:
            ax.plot(phase, beat, color=WAVE_COLORS["P"], lw=0.8, alpha=0.4)
        ax.set_title(f"{split} ({len(split_beats)} beats)")
        ax.set_xlabel("phase (rad)")
        ax.set_xlim(-math.pi, math.pi)
    axes[0, 0].set_ylabel(Y_LABEL)
    return fig


def _overlay(ax: Axes, t: np.ndarray, original: np.ndarray, decoded: np.ndarray) -> None:
    ax.plot(t, original, color=INPUT_COLOR, lw=OVERLAY_WIDTH, label="original")
    ax.plot(t, decoded, color=DECODED_COLOR, lw=OVERLAY_WIDTH, ls=(0, (4, 2)), label="reconstruction")


def plot_reconstruction_example(
    phase: np.ndarray, omega: float, theta: Sequence[float], original: np.ndarray, decoded: np.ndarray
) -> Figure:
    t = phase / omega
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(7.0, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12}
    )
    _overlay(top, t, original, decoded)
    for wave, angle in zip(WAVES, theta):
        top.text(angle / omega, 1.02, wave, transform=top.get_xaxis_transform(), ha="center", color=WAVE_COLORS[wave], fontweight="bold")
    top.set_ylabel(Y_LABEL)
    top.legend(loc="upper left", frameon=False)
    bottom.plot(t, decoded - original, color=SECONDARY_INK)
    bottom.axhline(0.0, color=REFERENCE_COLOR, lw=0.6)
    bottom.set_ylabel("residual")
    bottom.set_xlabel("time (s)")
    bottom.set_xlim(t.min(), t.max())
    return fig


def plot_reconstruction_examples(
    phase: np.ndarray, x: np.ndarray, decoded: np.ndarray, examples: Mapping[str, int]
) -> Figure:
    n = len(examples)
    fig, axes = plt.subplots(
        2, n, figsize=(3.6 * n, 4.2), sharex=True, sharey="row", gridspec_kw={"height_ratios": [3, 1], "hspace": 0.15, "wspace": 0.12}
    )
    for c, (label, i) in enumerate(examples.items()):
        top, bottom = axes[0, c], axes[1, c]
        _overlay(top, phase, x[i], decoded[i])
        top.set_title(f"{label}: RMSE {np.sqrt(np.mean((x[i] - decoded[i]) ** 2)):.1e}")
        bottom.plot(phase, decoded[i] - x[i], color=SECONDARY_INK)
        bottom.axhline(0.0, color=REFERENCE_COLOR, lw=0.6)
        bottom.set_xlabel("phase (rad)")
        bottom.set_xlim(-math.pi, math.pi)
        if c == 0:
            top.set_ylabel(Y_LABEL)
            bottom.set_ylabel("residual")
            top.legend(loc="upper left", frameon=False)
    return fig


def plot_reconstruction_error_distribution(rmse: np.ndarray) -> Figure:
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.hist(rmse, bins=60, color=WAVE_COLORS["P"])
    for label, value, style in (("median", np.median(rmse), "-"), ("95th percentile", np.percentile(rmse, 95), "--")):
        ax.axvline(value, color=REFERENCE_COLOR, lw=0.9, ls=style, label=f"{label} {value:.1e}")
    ax.set_xlabel("reconstruction RMSE per beat (model units)")
    ax.set_ylabel("test beats")
    ax.legend(frameon=False)
    return fig


def plot_error_boxplot(names: Sequence[str], error_pct: np.ndarray) -> Figure:
    x = _group_positions(names)
    fig, ax = plt.subplots(figsize=(9.0, 3.4))
    boxes = ax.boxplot(
        [error_pct[:, j] for j in range(len(names))],
        positions=x,
        widths=0.65,
        whis=(5, 95),
        showfliers=False,
        patch_artist=True,
        medianprops={"color": REFERENCE_COLOR, "lw": 1.2},
    )
    for patch, name in zip(boxes["boxes"], names):
        patch.set_facecolor(WAVE_COLORS[name.split("_")[1]])
        patch.set_edgecolor(SECONDARY_INK)
    ax.axhline(0.0, color=REFERENCE_COLOR, lw=0.7, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([parameter_label(name) for name in names])
    ax.set_ylabel("prediction error (% of range)")
    return fig


def plot_histograms(names: Sequence[str], values: np.ndarray, low: Sequence[float], high: Sequence[float]) -> Figure:
    fig, axes = _panel_grid(len(names), ncols=4, width=2.6, height=2.1)
    for j, (ax, name) in enumerate(zip(axes, names)):
        parameter = "_" in name
        ax.hist(values[:, j], bins=30, range=(low[j], high[j]), color=WAVE_COLORS[name.split("_")[1]] if parameter else SECONDARY_INK)
        ax.set_title(parameter_label(name) if parameter else "RR (s)")
        ax.set_xlim(low[j], high[j])
        ax.set_ylabel("beats", fontsize=7)
    return fig


def ecg_paper(ax: Axes, low: float, high: float) -> None:
    ax.set_xlim(0.0, ECG_DURATION_S)
    ax.set_ylim(low, high)
    ax.set_xticks(np.arange(0.0, ECG_DURATION_S + 1e-9, 0.2))
    ax.set_xticks(np.arange(0.0, ECG_DURATION_S + 1e-9, 0.04), minor=True)
    ax.set_yticks(np.arange(low, high + 1e-9, 0.5))
    ax.set_yticks(np.arange(low, high + 1e-9, 0.1), minor=True)
    ax.grid(which="major", color=PAPER_MAJOR, lw=0.6)
    ax.grid(which="minor", color=PAPER_MINOR, lw=0.3)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect(MV_PER_S)


def ecg_rows(signal: np.ndarray, fs: float) -> list[list[tuple[str, np.ndarray, np.ndarray]]]:
    rows = [[(name, c * COLUMN_S, (c + 1) * COLUMN_S) for c, name in enumerate(names)] for names in ECG_LAYOUT]
    rows.append([(RHYTHM_LEAD, 0.0, ECG_DURATION_S)])
    traces = []
    for row in rows:
        pieces = []
        for name, start, stop in row:
            i0, i1 = int(round(start * fs)), min(int(round(stop * fs)), signal.shape[-1])
            if i1 > i0:
                y = signal[LEADS.index(name), i0:i1]
                pieces.append((name, np.arange(i0, i1) / fs, y - np.median(y)))
        traces.append(pieces)
    return traces


def clinical_figure(panels: Sequence[tuple[str, np.ndarray, Sequence[tuple[float, float]]]], fs: float) -> Figure:
    blocks = [(title, ecg_rows(signal, fs), shaded) for title, signal, shaded in panels]
    limits = []
    for r in range(len(blocks[0][1])):
        ys = [y for _, rows, _ in blocks for _, _, y in rows[r]]
        limits.append((np.floor(2 * min(y.min() for y in ys)) / 2 - 0.5, np.ceil(2 * max(y.max() for y in ys)) / 2 + 0.5))
    heights = [high - low for low, high in limits]
    ratios = heights + ([GAP_MV] + heights) * (len(blocks) - 1)
    fig = plt.figure(figsize=(ECG_WIDTH_IN, ECG_WIDTH_IN / ECG_DURATION_S * MV_PER_S * sum(ratios) + len(blocks)))
    axes = list(fig.subplots(len(ratios), 1, squeeze=False, gridspec_kw={"height_ratios": ratios, "hspace": 0.02})[:, 0])
    for k, (title, rows, shaded) in enumerate(blocks):
        if k:
            axes.pop(0).axis("off")
        block = [axes.pop(0) for _ in rows]
        for ax, pieces, (low, high) in zip(block, rows, limits):
            ecg_paper(ax, low, high)
            for start, stop in shaded:
                ax.axvspan(start, stop, color=SHADE_COLOR, alpha=0.25, lw=0)
            for name, t, y in pieces:
                ax.plot(t, y, color=REFERENCE_COLOR, lw=0.8)
                ax.text(t[0] + 0.05, high - 0.1, name, fontsize=10, va="top")
            for j in range(1, len(pieces)):
                ax.plot([j * COLUMN_S] * 2, [-0.25, 0.25], color=REFERENCE_COLOR, lw=1.2)
        block[0].set_title(title, loc="left", fontsize=10)
    return fig
