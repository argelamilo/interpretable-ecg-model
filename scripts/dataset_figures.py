from __future__ import annotations

import argparse

import numpy as np
import torch

from ecg_representation.config import load_yaml, resolve_path, save_csv
from ecg_representation.dataset import SPLITS, load_dataset
from ecg_representation.generator import phase_grid
from ecg_representation.parameters import PARAMETER_NAMES
from ecg_representation.plots import apply_style, plot_histograms, plot_split_beats, save_figure

N_BEATS = 20


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out", default="results/dataset")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    data = load_dataset(resolve_path(cfg["dataset"]["path"]))
    out = resolve_path(args.out)
    rng = np.random.default_rng(args.seed)
    beats = {}
    for split, code in SPLITS.items():
        pool = data["beats"][data["split"] == code]
        beats[split] = pool[np.sort(rng.choice(len(pool), N_BEATS, replace=False))]
    phase = phase_grid(data["beats"].shape[1], dtype=torch.float64).numpy()
    rr_low, rr_high = (float(r) for r in cfg["rr_range"])
    low, high = data["box_low"], data["box_high"]

    apply_style()
    figures = {
        "random_beats": plot_split_beats(phase, beats),
        "histograms": plot_histograms(
            [*PARAMETER_NAMES, "RR"],
            np.column_stack([data["params"], data["rr"]]),
            [*low, rr_low],
            [*high, rr_high],
        ),
    }
    for stem, figure in figures.items():
        print(f"Written {save_figure(figure, out / stem)}")

    rows = [
        {
            "parameter": name,
            "reference": float(data["box_reference"][j]),
            "low": float(low[j]),
            "high": float(high[j]),
        }
        for j, name in enumerate(PARAMETER_NAMES)
    ]
    rows.append(
        {
            "parameter": "RR",
            "reference": float(cfg["generator"]["reference_rr_s"]),
            "low": rr_low,
            "high": rr_high,
        }
    )
    print(f"Written {save_csv(rows, out / 'sampling_ranges')}")


if __name__ == "__main__":
    main()
