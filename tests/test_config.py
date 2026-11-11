"""Tests for configuration loading."""

from ecg_representation.config import REPO_ROOT, load_yaml, resolve_path


def test_repo_root_contains_configs():
    assert (REPO_ROOT / "configs" / "default.yaml").is_file()
    assert (REPO_ROOT / "pyproject.toml").is_file()


def test_default_config_points_to_reference():
    cfg = load_yaml("configs/default.yaml")["generator"]
    assert resolve_path(cfg["reference_parameters"]).is_file()
    assert cfg["n_samples"] > 0 and cfg["rr_interval_s"] > 0
