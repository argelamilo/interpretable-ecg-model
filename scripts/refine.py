from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from ecg_representation.config import load_yaml, model_paths, resolve_path, save_csv
from ecg_representation.dataset import box_of, load_dataset, select
from ecg_representation.evaluation import (
    aggregate_over_seeds,
    find_runs,
    reconstruction_rmse,
    recovery_metrics,
    refine_parameters,
)
from ecg_representation.generator import generate_beat, phase_grid
from ecg_representation.parameters import PARAMETER_NAMES
from ecg_representation.plots import apply_style, plot_refinement, save_figure
from ecg_representation.training import load_run

KEYS = ("nmae_before", "nmae_after", "r2_before", "r2_after")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--model", choices=["vae", "ae"], default="vae")
    p.add_argument("--runs", default=None, help="default: results/<model>/runs")
    p.add_argument("--out", default=None, help="default: results/<model> (tables/ and figures/ inside)")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every seed_* run with a checkpoint")
    p.add_argument("--n-beats", type=int, default=200, help="first test beats to refine")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--record-every", type=int, default=100)
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir, tables, figures_dir = model_paths(cfg, args.model, args.runs, args.out)
    runs = find_runs(runs_dir, args.seeds)

    data = load_dataset(resolve_path(cfg["dataset"]["path"]))
    x, truth, rr = select(data, "test")
    x, truth, rr = x[: args.n_beats], truth[: args.n_beats].numpy(), rr[: args.n_beats]
    box = box_of(data)
    scale = ((box.high - box.low) / 2).numpy()
    decoded = generate_beat(
        torch.from_numpy(truth), phase_grid(x.shape[1], dtype=torch.float64), 2 * math.pi / rr.double(), float(data["z0"])
    )
    floor = float(np.median(reconstruction_rmse(x.numpy(), decoded.numpy())))
    print(f"Refining the first {len(x)} test beats; seeds {list(runs)}; decoder on the true parameters {floor:.1e}")

    rows, reconstruction_rows = [], []
    before, after, median_rmse = [], [], []
    for seed, run_dir in runs.items():
        model, _ = load_run(run_dir, device)
        steps, parameters, rmse = refine_parameters(
            model, x, rr, steps=args.steps, lr=args.lr, record_every=args.record_every, device=device
        )
        start = recovery_metrics(truth, parameters[0], scale)
        end = recovery_metrics(truth, parameters[-1], scale)
        error_before = np.abs((parameters[0] - truth) / scale).mean(axis=0)
        error_after = np.abs((parameters[-1] - truth) / scale).mean(axis=0)
        before.append(error_before)
        after.append(error_after)
        median_rmse.append(np.median(rmse, axis=1))
        for j, name in enumerate(PARAMETER_NAMES):
            rows.append(
                {
                    "seed": seed,
                    "parameter": name,
                    "nmae_before": float(error_before[j]),
                    "nmae_after": float(error_after[j]),
                    "r2_before": start[name]["r2"],
                    "r2_after": end[name]["r2"],
                }
            )
        reconstruction_rows.append(
            {
                "seed": seed,
                "n": len(x),
                "rmse_median_encoder": float(median_rmse[-1][0]),
                "rmse_median_refined": float(median_rmse[-1][-1]),
                "rmse_median_decoder_on_true_parameters": floor,
            }
        )

    summary_rows = aggregate_over_seeds(rows, ["parameter"], KEYS)
    for stem, content in {
        "refinement": rows,
        "refinement_summary": summary_rows,
        "refinement_reconstruction": reconstruction_rows,
    }.items():
        print(f"Written {save_csv(content, tables / stem)}")
    apply_style()
    figure = plot_refinement(steps, np.array(median_rmse), floor, PARAMETER_NAMES, np.array(before), np.array(after))
    print(f"Written {save_figure(figure, figures_dir / 'refinement')}")

    print(f"\nrefinement from the encoder output ({args.steps} steps, {len(x)} beats): mean |normalised error| before -> after")
    for entry in summary_rows:
        print(
            f"  {entry['parameter']:8s} {entry['nmae_before_mean']:.3f} -> {entry['nmae_after_mean']:.3f}   "
            f"R2 {entry['r2_before_mean']:.3f} -> {entry['r2_after_mean']:.3f}"
        )
    for row in reconstruction_rows:
        print(
            f"  seed {row['seed']}: median reconstruction RMSE {row['rmse_median_encoder']:.2e} -> {row['rmse_median_refined']:.2e}"
        )


if __name__ == "__main__":
    main()
