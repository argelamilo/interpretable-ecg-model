"""Train the VAE on the training split of the synthetic dataset."""

from __future__ import annotations

import argparse
import math

import torch

from ecg_representation.config import load_yaml, model_paths, resolve_path
from ecg_representation.dataset import box_of, load_dataset, select
from ecg_representation.model import build_model, reference_input_scale
from ecg_representation.plots import apply_style, plot_training_history, save_figure
from ecg_representation.training import train_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--model", choices=["vae", "ae"], default="vae")
    p.add_argument("--data", default=None, help="default: dataset.path from the config")
    p.add_argument("--out", default=None, help="default: results/<model>/runs/seed_<seed>")
    p.add_argument("--seed", type=int, default=None, help="default: training.seed from the config")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    model_cfg, train_cfg = cfg["model"], cfg["training"]
    seed = int(train_cfg["seed"] if args.seed is None else args.seed)
    data_path = resolve_path(args.data or cfg["dataset"]["path"])
    out = resolve_path(args.out) if args.out else model_paths(cfg, args.model)[0] / f"seed_{seed}"
    data = load_dataset(data_path)
    x_train, _, rr_train = select(data, "train")
    x_val, _, rr_val = select(data, "val")
    box = box_of(data)
    rr_range = [float(r) for r in cfg["rr_range"]]
    reference_omega = 2 * math.pi / float(cfg["generator"]["reference_rr_s"])
    n_samples = int(data["beats"].shape[1])
    epochs = int(args.epochs or train_cfg["epochs"])
    sigma_x = float(model_cfg["likelihood_std"])
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    run_config = {
        "model_type": args.model,
        "data_path": str(data_path),
        "box": box.to_dict(),
        "n_samples": n_samples,
        "z0": float(data["z0"]),
        "sigma_x": sigma_x,
        "input_scale": reference_input_scale(box, reference_omega, n_samples),
        "rr_range": rr_range,
        "encoder": {
            "channels": [int(c) for c in model_cfg["channels"]],
            "kernel_size": int(model_cfg["kernel_size"]),
            "hidden": int(model_cfg["hidden"]),
        },
        "training": {
            "epochs": epochs,
            "batch_size": int(train_cfg["batch_size"]),
            "lr": float(train_cfg["lr"]),
            "seed": seed,
        },
    }
    torch.manual_seed(seed)
    model = build_model(run_config)
    print(f"Training on {len(x_train)} beats, validating on {len(x_val)} ({device}), seed {seed}; output {out}")
    history = train_model(
        model,
        x_train,
        rr_train,
        x_val,
        rr_val,
        epochs=epochs,
        batch_size=run_config["training"]["batch_size"],
        lr=run_config["training"]["lr"],
        seed=run_config["training"]["seed"],
        device=device,
        out_dir=out,
        run_config=run_config,
    )
    apply_style()
    print(f"Written {save_figure(plot_training_history(history), out / 'training_history')}")


if __name__ == "__main__":
    main()
