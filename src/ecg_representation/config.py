"""Loading of YAML configuration files.

Relative paths inside configs are interpreted relative to the repository root,
so scripts behave the same regardless of the current working directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

#: Repository root (``src/ecg_representation/config.py`` -> three levels up).
REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    """Return ``path`` as an absolute path, interpreting relative paths from the repo root."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""
    with open(resolve_path(path), encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a mapping at the top level.")
    return data
