from __future__ import annotations

import argparse

import numpy as np
import torch

from ecg_representation.config import load_yaml, model_paths, resolve_path, save_csv
from ecg_representation.dataset import box_of, load_dataset, select
from ecg_representation.evaluation import (
    RECOVERY_CATEGORIES,
    aggregate_over_seeds,
    find_runs,
    predict,
    reconstruction_rmse,
    reconstruction_summary,
    recovery_categories,
    recovery_category,
    recovery_metrics,
)
from ecg_representation.generator import phase_grid
from ecg_representation.parameters import PARAMETER_NAMES
from ecg_representation.plots import (
    apply_style,
    plot_error_boxplot,
    plot_metric_by_parameter,
    plot_reconstruction_error_distribution,
    plot_reconstruction_example,
    plot_reconstruction_examples,
    plot_recovery,
    save_figure,
)
from ecg_representation.training import load_run

METRICS = ("mae", "normalized_rmse", "r2", "rmse")
RECONSTRUCTION_KEYS = ("mean", "median", "p95")
EXAMPLE_QUANTILES = {"Good": 0.05, "Average": 0.5, "Poor": 0.95}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--model", choices=["vae", "ae"], default="vae")
    p.add_argument("--runs", default=None, help="default: results/<model>/runs")
    p.add_argument("--out", default=None, help="default: results/<model> (tables/ and figures/ inside)")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every seed_* run with a checkpoint")
    p.add_argument("--figure-seed", type=int, default=0)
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
    truth, x, omega = truth.numpy(), x.numpy(), 2 * np.pi / rr.numpy()
    box = box_of(data)
    width = (box.high - box.low).numpy()
    print(f"{args.model.upper()}: test split {len(x)} beats, RR {float(rr.min()):.3f}-{float(rr.max()):.3f} s; seeds {list(runs)}")

    figure_seed = args.figure_seed if args.figure_seed in runs else next(iter(runs))
    rows, category_rows, reconstruction_rows, estimates, decoded = [], [], [], {}, {}
    for seed, run_dir in runs.items():
        model, _ = load_run(run_dir, device)
        estimate, reconstruction = predict(model, torch.from_numpy(x), rr, device=device)
        estimates[seed], decoded[seed] = estimate, reconstruction
        for name, metrics in recovery_metrics(truth, estimate, width / 2).items():
            rows.append({"seed": seed, "parameter": name, **metrics})
        category_rows.extend({"seed": seed, **row} for row in recovery_categories(truth, estimate, width))
        summary = reconstruction_summary(reconstruction_rmse(x, reconstruction))
        reconstruction_rows.append({"seed": seed, "n": len(x), **{f"rmse_{key}": value for key, value in summary.items()}})

    summary_rows = aggregate_over_seeds(rows, ["parameter"], METRICS)
    reconstruction_keys = [f"rmse_{key}" for key in RECONSTRUCTION_KEYS]
    reconstruction_summary_rows = aggregate_over_seeds(reconstruction_rows, [], reconstruction_keys)
    category_keys = ["median_error_pct", *(f"share_{label}" for label, _ in RECOVERY_CATEGORIES)]
    category_summary_rows = [
        {
            "parameter": entry["parameter"],
            "category": recovery_category(entry["median_error_pct_mean"]),
            **{key: value for key, value in entry.items() if key != "parameter"},
        }
        for entry in aggregate_over_seeds(category_rows, ["parameter"], category_keys)
    ]
    for stem, content in {
        "parameter_metrics": rows,
        "summary": summary_rows,
        "recovery_categories": category_rows,
        "recovery_categories_summary": category_summary_rows,
        "reconstruction": reconstruction_rows,
        "reconstruction_summary": reconstruction_summary_rows,
    }.items():
        print(f"Written {save_csv(content, tables / stem)}")

    r2 = np.array([[row["r2"] for row in rows if row["seed"] == seed] for seed in runs])
    figure_r2 = {row["parameter"]: row["r2"] for row in rows if row["seed"] == figure_seed}
    estimate, reconstruction = estimates[figure_seed], decoded[figure_seed]
    error_pct = 100 * (estimate - truth) / width
    rmse = reconstruction_rmse(x, reconstruction)
    order = np.argsort(rmse)
    at = {label: int(order[round(q * (len(order) - 1))]) for label, q in EXAMPLE_QUANTILES.items()}
    phase = phase_grid(x.shape[1], dtype=torch.float64).numpy()
    average = at["Average"]

    apply_style()
    for stem, figure in {
        f"scatter_seed_{figure_seed}": plot_recovery(PARAMETER_NAMES, truth, estimate, figure_r2),
        "r2_by_parameter": plot_metric_by_parameter(PARAMETER_NAMES, r2),
        "parameter_error_boxplot": plot_error_boxplot(PARAMETER_NAMES, error_pct),
        "reconstruction_example": plot_reconstruction_example(phase, omega[average], truth[average, :5], x[average], reconstruction[average]),
        "reconstruction_good_average_poor": plot_reconstruction_examples(phase, x, reconstruction, at),
        "reconstruction_error_distribution": plot_reconstruction_error_distribution(rmse),
    }.items():
        print(f"Written {save_figure(figure, figures_dir / stem)}")

    print(f"{'parameter':10s} {'R2 mean':>8s} {'R2 sd':>7s} {'nRMSE':>7s} {'MAE':>10s}")
    for entry in summary_rows:
        print(
            f"{entry['parameter']:10s} {entry['r2_mean']:8.4f} {entry['r2_sd']:7.4f} "
            f"{entry['normalized_rmse_mean']:7.4f} {entry['mae_mean']:10.3e}"
        )
    print(f"\n{'parameter':10s} {'median error (% of range)':>26s}  category")
    for entry in category_summary_rows:
        print(f"{entry['parameter']:10s} {entry['median_error_pct_mean']:26.2f}  {entry['category']}")
    reconstruction_mean = reconstruction_summary_rows[0]
    print(
        f"reconstruction RMSE: mean {reconstruction_mean['rmse_mean_mean']:.2e}, median {reconstruction_mean['rmse_median_mean']:.2e}, "
        f"p95 {reconstruction_mean['rmse_p95_mean']:.2e} (averages over seeds)"
    )


if __name__ == "__main__":
    main()
