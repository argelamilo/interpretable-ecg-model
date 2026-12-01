"""Tests for configuration loading."""

from ecg_representation.config import REPO_ROOT, load_yaml, model_paths, resolve_path


def test_repo_root_contains_configs():
    assert (REPO_ROOT / "configs" / "default.yaml").is_file()
    assert (REPO_ROOT / "pyproject.toml").is_file()


def test_default_config_points_to_reference():
    cfg = load_yaml("configs/default.yaml")
    assert resolve_path(cfg["generator"]["reference_parameters"]).is_file()
    assert cfg["generator"]["n_samples"] > 0 and cfg["generator"]["reference_rr_s"] == 1.2
    low, high = cfg["rr_range"]
    assert 0 < low < high
    assert abs(sum(cfg["dataset"]["split"]) - 1.0) < 1e-9


def test_model_paths_separate_the_models():
    cfg = load_yaml("configs/default.yaml")
    for model in ("vae", "ae"):
        runs, tables, figures = model_paths(cfg, model)
        assert runs == REPO_ROOT / "results" / model / "runs"
        assert tables.parent == figures.parent == runs.parent
    assert model_paths(cfg, "vae", runs="elsewhere", out="out")[0] == REPO_ROOT / "elsewhere"
    assert model_paths(cfg, "vae", out="out")[1] == REPO_ROOT / "out" / "tables"
