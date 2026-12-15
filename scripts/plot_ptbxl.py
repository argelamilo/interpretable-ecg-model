from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecg_representation.config import resolve_path, save_csv
from ecg_representation.leads import LEADS
from ecg_representation.plots import REFERENCE_COLOR, WAVE_COLORS, apply_style, clinical_figure, save_figure
from ecg_representation.ptbxl import SUPERCLASSES, flat_tail_start, load_metadata, load_recording, r_peaks

BEAT_WINDOW_S = (-0.25, 0.5)
PR_WINDOW_S = (-0.08, -0.06)
CLASS_COLORS = dict(zip(SUPERCLASSES, WAVE_COLORS.values()))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/ptbxl")
    p.add_argument("--out", default="results/ptbxl/plots")
    p.add_argument("--per-class", type=int, default=4)
    p.add_argument("--n-overlay", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def class_pool(metadata: pd.DataFrame, name: str, rng: np.random.Generator) -> pd.DataFrame:
    pool = metadata[metadata["single_class"] & metadata[name] & metadata["fold"].between(1, 8) & ~metadata["pacemaker"]]
    return pool.iloc[rng.permutation(len(pool))]


def middle_beat(signal: np.ndarray, fs: float, peaks: np.ndarray, end: int) -> np.ndarray | None:
    lo, hi = int(round(BEAT_WINDOW_S[0] * fs)), int(round(BEAT_WINDOW_S[1] * fs))
    inside = peaks[(peaks + lo >= 0) & (peaks + hi < end)]
    if len(inside) == 0:
        return None
    r = inside[np.argmin(np.abs(inside - end / 2))]
    beat = signal[:, r + lo : r + hi + 1]
    pr = np.arange(int(round(PR_WINDOW_S[0] * fs)), int(round(PR_WINDOW_S[1] * fs)) + 1) - lo
    return beat - beat[:, pr].mean(axis=1, keepdims=True)


def variation_figure(beats: dict[str, np.ndarray], fs: float):
    t = 1000.0 * (np.arange(next(iter(beats.values())).shape[-1]) / fs + BEAT_WINDOW_S[0])
    everything = np.concatenate([b.ravel() for b in beats.values()])
    low, high = np.percentile(everything, [0.2, 99.8])
    fig, axes = plt.subplots(len(beats), len(LEADS), figsize=(2.0 * len(LEADS), 2.1 * len(beats)), sharex=True, sharey=True)
    for row, (name, stack) in zip(axes, beats.items()):
        for j, (ax, lead) in enumerate(zip(row, LEADS)):
            ax.axhline(0.0, color=REFERENCE_COLOR, lw=0.4, alpha=0.4)
            ax.plot(t, stack[:, j].T, color=REFERENCE_COLOR, lw=0.4, alpha=0.12)
            ax.plot(t, np.median(stack[:, j], axis=0), color=CLASS_COLORS[name], lw=1.8)
            if name == SUPERCLASSES[0]:
                ax.set_title(lead)
        row[0].set_ylabel(f"{name}\n(n = {len(stack)})\nmV")
    for ax in axes[-1]:
        ax.set_xlabel("ms from R")
    axes[0, 0].set_ylim(low, high)
    return fig


def main() -> None:
    args = parse_args()
    root = resolve_path(args.root)
    out = resolve_path(args.out)
    metadata = load_metadata(root)
    rng = np.random.default_rng(args.seed)
    apply_style()

    shown, beats, fs = [], {}, None
    for name in SUPERCLASSES:
        stack = []
        for _, row in class_pool(metadata, name, rng).iterrows():
            if len(stack) >= args.n_overlay:
                break
            signal, fs = load_recording(root, row["filename"])
            if not np.isfinite(signal).all():
                continue
            peaks = r_peaks(signal, fs)
            end = flat_tail_start(signal)
            beat = middle_beat(signal, fs, peaks, end)
            if beat is None or len(peaks) < 3:
                continue
            if len(shown) < (SUPERCLASSES.index(name) + 1) * args.per_class:
                hr = 60.0 * fs / np.median(np.diff(peaks))
                title = (
                    f"ecg_id {row['ecg_id']} | {name} | {row['statements']} | axis {row['heart_axis'] or '-'} | {hr:.0f} bpm"
                    f" | raw, median removed per lead segment | 25 mm/s, 10 mm/mV"
                )
                save_figure(clinical_figure([(title, signal[:, :end], ())], fs), out / "examples" / f"{name}_{row['ecg_id']}")
                shown.append({"ecg_id": int(row["ecg_id"]), "class": name, "statements": row["statements"], "heart_axis": row["heart_axis"]})
            stack.append(beat)
        beats[name] = np.stack(stack)
        print(f"{name}: {len(stack)} beats, examples {[s['ecg_id'] for s in shown if s['class'] == name]}")

    print(f"Written {save_csv(shown, out / 'examples')}")
    print(f"Written {save_figure(variation_figure(beats, fs), out / 'variation_by_class')}")


if __name__ == "__main__":
    main()
