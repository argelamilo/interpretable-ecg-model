"""YAML loading with paths relative to the repository root."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def model_paths(
    cfg: Mapping[str, Any], model: str, runs: str | Path | None = None, out: str | Path | None = None
) -> tuple[Path, Path, Path]:
    root = resolve_path(out) if out else resolve_path(cfg["results_dir"]) / model
    return (resolve_path(runs) if runs else root / "runs"), root / "tables", root / "figures"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(resolve_path(path), encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a mapping at the top level.")
    return data


def save_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    path = Path(path).with_suffix(".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path
