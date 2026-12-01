from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

from ecg_representation.config import load_yaml, resolve_path
from ecg_representation.dataset import SPLITS, generate_dataset, load_dataset, save_dataset
from ecg_representation.generator import generate_beat, phase_grid
from ecg_representation.parameters import PARAMETER_NAMES, load_reference_parameters
from ecg_representation.sampling import box_from_config

R_PEAK_MV = 1.2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def check_finite(data: dict[str, np.ndarray]) -> None:
    for key in ("beats", "params", "rr"):
        if not np.isfinite(data[key]).all():
            raise ValueError(f"{key} contains NaN or infinite values.")


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    reference = load_reference_parameters(cfg["generator"]["reference_parameters"])
    out = resolve_path(cfg["dataset"]["path"])
    if out.exists() and not args.overwrite:
        data = load_dataset(out)
        print(f"{out} exists; not regenerated.")
    else:
        data = generate_dataset(
            box_from_config(cfg["sampling"], reference),
            int(cfg["dataset"]["n_beats"]),
            cfg["rr_range"],
            z0=float(cfg["generator"]["z0"]),
            n_samples=int(cfg["generator"]["n_samples"]),
            seed=int(cfg["dataset"]["seed"]),
            split_fractions=[float(f) for f in cfg["dataset"]["split"]],
        )
        save_dataset(out, data)
        print(f"Saved {out}")
    check_finite(data)
    counts = {split: int(np.sum(data["split"] == code)) for split, code in SPLITS.items()}
    print(f"NaN/inf check passed for beats, params and rr; {counts}, RR {data['rr'].min():.3f}-{data['rr'].max():.3f} s")

    phase = phase_grid(data["beats"].shape[1], dtype=torch.float64)
    r_peak = float(generate_beat(reference.as_vector(torch.float64), phase, 2 * math.pi).max())
    meta = {
        "parameter_names": list(PARAMETER_NAMES),
        "rr_range": [float(r) for r in cfg["rr_range"]],
        "amplitude": {
            "unit": "model units",
            "scale": 1.0,
            "mv_per_model_unit": R_PEAK_MV / r_peak,
            "mv_convention": "R peak of the reference beat at RR = 1 s is 1.2 mV",
        },
    }
    meta_path = out.with_name("dataset_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Written {meta_path}")


if __name__ == "__main__":
    main()
