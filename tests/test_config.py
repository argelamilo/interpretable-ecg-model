from ecg_representation.config import REPO_ROOT, load_yaml, model_paths, resolve_path


def test_repo_root_contains_configs():
    assert (REPO_ROOT / "configs" / "default.yaml").is_file()
    assert (REPO_ROOT / "pyproject.toml").is_file()


def test_default_config_points_to_reference():
    cfg = load_yaml("configs/default.yaml")
    assert resolve_path(cfg["generator"]["reference_parameters"]).is_file()
    assert cfg["generator"]["fs"] > 0 and cfg["generator"]["tau"] == 1.0
    assert cfg["heart_rate"]["hr_mean"] > 0


def test_model_paths_are_derived_from_the_results_directory():
    cfg = load_yaml("configs/default.yaml")
    runs, tables, figures = model_paths(cfg, "vae")
    assert runs == REPO_ROOT / "results" / "vae" / "runs"
    assert tables.parent == figures.parent == runs.parent
    assert model_paths(cfg, "vae", runs="elsewhere", out="out")[0] == REPO_ROOT / "elsewhere"
    assert model_paths(cfg, "vae", out="out")[1] == REPO_ROOT / "out" / "tables"
