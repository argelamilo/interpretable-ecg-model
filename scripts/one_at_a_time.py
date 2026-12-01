from __future__ import annotations

import argparse
import csv

import numpy as np
import torch

from ecg_representation.config import load_yaml, model_paths, resolve_path, save_csv
from ecg_representation.dataset import generate_one_at_a_time, load_dataset, save_dataset
from ecg_representation.evaluation import aggregate_over_seeds, find_runs, predict, recovery_metrics
from ecg_representation.parameters import PARAMETER_NAMES, load_reference_parameters
from ecg_representation.plots import apply_style, plot_recovery, save_figure
from ecg_representation.sampling import box_from_config
from ecg_representation.training import load_run

GOOD = 0.9


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--model", choices=["vae", "ae"], default="vae")
    p.add_argument("--runs", default=None, help="default: results/<model>/runs")
    p.add_argument("--out", default=None, help="default: results/<model> (tables/ and figures/ inside)")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every seed_* run with a checkpoint")
    p.add_argument("--n-values", type=int, default=200, help="beats per varied parameter")
    p.add_argument("--seed", type=int, default=1, help="seed of the test beats")
    p.add_argument("--figure-seed", type=int, default=0)
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    return p.parse_args()


def category(alone: float, joint: float) -> str:
    if alone < GOOD:
        return "weak alone"
    return "good alone and jointly" if joint >= GOOD else "good alone, weak jointly"


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir, tables, figures_dir = model_paths(cfg, args.model, args.runs, args.out)
    runs = find_runs(runs_dir, args.seeds)

    path = resolve_path(cfg["dataset"]["path"]).with_name("one_at_a_time_test.npz")
    if path.exists():
        data = load_dataset(path)
        print(f"{path} exists; not regenerated.")
    else:
        reference = load_reference_parameters(cfg["generator"]["reference_parameters"])
        data = generate_one_at_a_time(
            box_from_config(cfg["sampling"], reference),
            args.n_values,
            cfg["rr_range"],
            z0=float(cfg["generator"]["z0"]),
            n_samples=int(cfg["generator"]["n_samples"]),
            seed=args.seed,
        )
        save_dataset(path, data)
        print(f"Saved {path}")
    x, rr = torch.from_numpy(data["beats"]), torch.from_numpy(data["rr"])
    truth, varied = data["params"], data["varied"]
    low, high = data["box_low"], data["box_high"]
    scale = (high - low) / 2
    print(f"One-at-a-time test: {len(x)} beats, {int((varied == 0).sum())} per parameter; seeds {list(runs)}")

    rows, estimates = [], {}
    for seed, run_dir in runs.items():
        model, _ = load_run(run_dir, device)
        estimate, _ = predict(model, x, rr, device=device)
        estimates[seed] = estimate
        for j, name in enumerate(PARAMETER_NAMES):
            mask = varied == j
            metrics = recovery_metrics(truth[mask][:, [j]], estimate[mask][:, [j]], scale[[j]], names=[name])[name]
            rows.append({"seed": seed, "parameter": name, "r2": metrics["r2"], "mae_pct": 100 * metrics["mae"] / (high[j] - low[j])})
    alone = {row["parameter"]: row for row in aggregate_over_seeds(rows, ["parameter"], ["r2", "mae_pct"])}

    with open(tables / "summary.csv", encoding="utf-8") as f:
        joint = {row["parameter"]: row for row in csv.DictReader(f)}
    table = []
    for j, name in enumerate(PARAMETER_NAMES):
        width = float(high[j] - low[j])
        table.append(
            {
                "parameter": name,
                "n_seeds": alone[name]["n_seeds"],
                "r2_joint": float(joint[name]["r2_mean"]),
                "r2_joint_sd": float(joint[name]["r2_sd"]),
                "mae_pct_joint": 100 * float(joint[name]["mae_mean"]) / width,
                "mae_pct_joint_sd": 100 * float(joint[name]["mae_sd"]) / width,
                "r2_alone": alone[name]["r2_mean"],
                "r2_alone_sd": alone[name]["r2_sd"],
                "mae_pct_alone": alone[name]["mae_pct_mean"],
                "mae_pct_alone_sd": alone[name]["mae_pct_sd"],
            }
        )
    print(f"Written {save_csv(table, tables / 'recovery_table')}")

    figure_seed = args.figure_seed if args.figure_seed in runs else next(iter(runs))
    columns = range(len(PARAMETER_NAMES))
    truth_alone = np.stack([truth[varied == j][:, j] for j in columns], axis=1)
    estimate_alone = np.stack([estimates[figure_seed][varied == j][:, j] for j in columns], axis=1)
    r2_figure = {row["parameter"]: row["r2"] for row in rows if row["seed"] == figure_seed}
    apply_style()
    print(f"Written {save_figure(plot_recovery(PARAMETER_NAMES, truth_alone, estimate_alone, r2_figure), figures_dir / 'one_at_a_time_scatter')}")

    print(f"\n{'parameter':10s} {'R2 alone':>9s} {'sd':>6s} {'MAE% alone':>11s} {'R2 joint':>9s} {'MAE% joint':>11s}  category (good: R2 >= {GOOD})")
    for row in table:
        print(
            f"{row['parameter']:10s} {row['r2_alone']:9.3f} {row['r2_alone_sd']:6.3f} {row['mae_pct_alone']:11.2f} "
            f"{row['r2_joint']:9.3f} {row['mae_pct_joint']:11.2f}  {category(row['r2_alone'], row['r2_joint'])}"
        )


if __name__ == "__main__":
    main()
