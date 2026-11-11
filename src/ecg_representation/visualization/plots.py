"""Thesis-quality figures for inspecting the generator.

All functions take plain arrays/tensors and return Matplotlib figures; they do
not compute anything model-related themselves, so what is plotted is exactly
what the calling script generated.

Colour conventions
------------------
* Wave components P, Q, R, S, T: fixed categorical order (one colour per wave,
  never reassigned), always also identified by a direct text label.
* Parameter sweeps: diverging blue (decrease) -> grey -> red (increase), with
  the reference beat drawn in black on top.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from ecg_representation.generator.parameters import PARAMETER_GROUPS, PARAMETER_UNITS, WAVES

#: One fixed colour per wave (categorical order P, Q, R, S, T).
WAVE_COLORS: dict[str, str] = {
    "P": "#2a78d6",
    "Q": "#eb6834",
    "R": "#1baf7a",
    "S": "#eda100",
    "T": "#e87ba4",
}
REFERENCE_COLOR = "#0b0b0b"
SECONDARY_INK = "#52514e"
GRID_COLOR = "#e1e0d9"

#: Diverging map for "below reference" (blue) -> "above reference" (red).
SWEEP_CMAP = LinearSegmentedColormap.from_list(
    "sweep_diverging", ["#1c5cab", "#86b6ef", "#c3c2b7", "#f0a09f", "#b42d2c"]
)

Y_LABEL = "z (model units)"
T_LABEL = "time relative to R peak (s)"
PHASE_LABEL = r"phase $\theta$ (rad)"


def apply_style() -> None:
    """Matplotlib defaults suited to thesis figures (vector output, recessive grid)."""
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
            "pdf.fonttype": 42,  # embed TrueType fonts (editable text in PDFs)
        }
    )


def _np(x: torch.Tensor | np.ndarray) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def save_figure(fig: Figure, path_stem: str | Path) -> list[Path]:
    """Save ``fig`` as both PDF (for LaTeX) and PNG (for quick viewing)."""
    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".pdf"), stem.with_suffix(".png")]
    for p in paths:
        fig.savefig(p)
    return paths


def param_tex(group: str, wave: str) -> str:
    """LaTeX symbol for a parameter, e.g. ``param_tex("theta", "R") == r"$\\theta_R$"``."""
    symbol = r"\theta" if group == "theta" else group
    return f"${symbol}_{wave}$"


def _add_phase_axis(ax: plt.Axes, omega: float) -> None:
    """Secondary x-axis on top showing the phase theta = omega * t."""
    sec = ax.secondary_xaxis("top", functions=(lambda t: t * omega, lambda th: th / omega))
    sec.set_xlabel(PHASE_LABEL, color=SECONDARY_INK)
    sec.tick_params(colors=SECONDARY_INK)


def plot_reference_beat(
    phase: torch.Tensor | np.ndarray,
    beat: torch.Tensor | np.ndarray,
    components: torch.Tensor | np.ndarray,
    omega: float,
    theta_events: Sequence[float],
    *,
    title: str | None = None,
) -> Figure:
    """Reference beat (top) and its five Gaussian components (bottom).

    Args:
        phase: ``(N,)`` phase grid.
        beat: ``(N,)`` generated beat.
        components: ``(5, N)`` individual wave contributions.
        omega: angular velocity (rad/s) used to convert phase to time.
        theta_events: the five event angles theta_i (rad), marked on the beat.
    """
    phase, beat, components = _np(phase), _np(beat), _np(components)
    t = phase / omega

    fig, (ax_beat, ax_comp) = plt.subplots(2, 1, figsize=(6.3, 5.2), sharex=True, gridspec_kw={"hspace": 0.12})

    ax_beat.plot(t, beat, color=REFERENCE_COLOR, label="generated beat (Eq. 6)")
    for w, th in zip(WAVES, theta_events):
        t_ev = th / omega
        y_ev = np.interp(th, phase, beat)
        ax_beat.plot(t_ev, y_ev, "o", ms=6, color=WAVE_COLORS[w], mec="white", mew=1.2, zorder=3)
        ax_beat.annotate(
            rf"$\theta_{w}$", (t_ev, y_ev), xytext=(0, 8 if y_ev >= 0 else -14),
            textcoords="offset points", ha="center", fontsize=8, color=SECONDARY_INK,
        )
    ax_beat.set_ylabel(Y_LABEL)
    ax_beat.legend(loc="upper left", frameon=False)
    _add_phase_axis(ax_beat, omega)
    if title:
        ax_beat.set_title(title, pad=28)

    for i, w in enumerate(WAVES):
        ax_comp.plot(t, components[i], color=WAVE_COLORS[w], label=w)
        k = int(np.argmax(np.abs(components[i])))
        ax_comp.annotate(
            w, (t[k], components[i, k]), xytext=(4, 2 if components[i, k] >= 0 else -10),
            textcoords="offset points", fontsize=8, color=SECONDARY_INK,
        )
    ax_comp.axhline(0, color="#c3c2b7", lw=0.8, zorder=0)
    ax_comp.set_ylabel(r"component $a_i b_i^2/\omega \cdot e^{-\Delta\theta_i^2/2b_i^2}$", fontsize=8)
    ax_comp.set_xlabel(T_LABEL)
    ax_comp.legend(title="wave", ncols=5, loc="upper left", frameon=False)
    ax_comp.set_xlim(t.min(), t.max())
    return fig


def plot_parameter_sweeps(
    phase: torch.Tensor | np.ndarray,
    omega: float,
    reference_beat: torch.Tensor | np.ndarray,
    sweeps: dict[str, tuple[np.ndarray, np.ndarray]],
    sweep_labels: dict[str, str],
    theta_events: Sequence[float],
    b_ref: Sequence[float],
) -> Figure:
    """3 x 5 grid: rows = parameter type (theta, a, b), columns = wave (P..T).

    Args:
        phase: ``(N,)`` phase grid.
        omega: angular velocity (rad/s).
        reference_beat: ``(N,)`` beat at the reference parameters.
        sweeps: ``{"a_R": (offsets, beats), ...}`` where ``offsets`` (``(K,)``) are the
            *normalised* perturbations in [-1, 1] (used for colour) and ``beats``
            is ``(K, N)``.
        sweep_labels: per parameter group, text describing the sweep range
            (e.g. ``{"a": "±20 %"}``) shown in the row label.
        theta_events, b_ref: reference positions/widths, used to zoom each column.
    """
    phase, reference_beat = _np(phase), _np(reference_beat)
    t = phase / omega
    fig, axes = plt.subplots(3, 5, figsize=(11.5, 6.6), gridspec_kw={"hspace": 0.45, "wspace": 0.38})

    for r, group in enumerate(PARAMETER_GROUPS):
        for c, w in enumerate(WAVES):
            ax = axes[r, c]
            name = f"{group}_{w}"
            offsets, beats = sweeps[name]
            for off, beat in zip(_np(offsets), _np(beats)):
                ax.plot(t, beat, color=SWEEP_CMAP(0.5 * (off + 1.0)), lw=1.2)
            ax.plot(t, reference_beat, color=REFERENCE_COLOR, lw=1.0, ls="--", label="reference")
            # Zoom on the wave's neighbourhood so small waves (P, T) are readable.
            half = 3.5 * b_ref[c] + 0.25
            ax.set_xlim((theta_events[c] - half) / omega, (theta_events[c] + half) / omega)
            ax.set_title(f"vary {param_tex(group, w)}")
            if c == 0:
                ax.set_ylabel(f"{Y_LABEL}\n[{group}: {sweep_labels[group]}]", fontsize=8)
            if r == 2:
                ax.set_xlabel(T_LABEL, fontsize=8)

    sm = plt.cm.ScalarMappable(cmap=SWEEP_CMAP, norm=plt.Normalize(-1, 1))
    cbar = fig.colorbar(sm, ax=axes, location="right", fraction=0.015, pad=0.02)
    cbar.set_ticks([-1, 0, 1])
    cbar.set_ticklabels(["max decrease", "reference", "max increase"])
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=7)
    return fig


def plot_group_overview(
    phase: torch.Tensor | np.ndarray,
    omega: float,
    reference_beat: torch.Tensor | np.ndarray,
    sweeps: dict[str, tuple[np.ndarray, np.ndarray]],
    group: str,
    sweep_label: str,
) -> Figure:
    """Full-beat view of the extreme perturbations of one parameter group (one panel per wave)."""
    if group not in PARAMETER_GROUPS:
        raise ValueError(f"group must be one of {PARAMETER_GROUPS}")
    phase, reference_beat = _np(phase), _np(reference_beat)
    t = phase / omega
    fig, axes = plt.subplots(1, 5, figsize=(11.5, 2.6), sharey=True, gridspec_kw={"wspace": 0.12})
    for c, w in enumerate(WAVES):
        ax = axes[c]
        offsets, beats = sweeps[f"{group}_{w}"]
        offsets, beats = _np(offsets), _np(beats)
        lo, hi = int(np.argmin(offsets)), int(np.argmax(offsets))
        ax.plot(t, beats[lo], color=SWEEP_CMAP(0.0), lw=1.2, label="max decrease")
        ax.plot(t, beats[hi], color=SWEEP_CMAP(1.0), lw=1.2, label="max increase")
        ax.plot(t, reference_beat, color=REFERENCE_COLOR, lw=1.0, ls="--", label="reference")
        ax.set_title(f"{param_tex(group, w)} ({sweep_label})")
        ax.set_xlabel("t (s)")
        ax.set_xlim(t.min(), t.max())
    axes[0].set_ylabel(Y_LABEL)
    axes[0].legend(loc="upper left", frameon=False, fontsize=7)
    unit = PARAMETER_UNITS[group]
    fig.suptitle(f"One-at-a-time variation of {group} ({unit}), full beat", y=1.04)
    return fig
