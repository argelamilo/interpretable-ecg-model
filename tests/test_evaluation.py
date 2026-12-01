"""Parameter-recovery metrics and prediction."""

import math

import numpy as np
import torch

import pytest

from ecg_representation.evaluation import (
    aggregate_over_seeds,
    find_runs,
    predict,
    reconstruction_rmse,
    reconstruction_summary,
    recovery_categories,
    recovery_category,
    recovery_metrics,
    refine_parameters,
)
from ecg_representation.model import ParameterVAE
from ecg_representation.parameters import PARAMETER_NAMES


def test_metrics_for_perfect_predictions():
    truth = np.random.default_rng(0).uniform(size=(100, 15))
    metrics = recovery_metrics(truth, truth, np.ones(15))
    assert set(metrics) == set(PARAMETER_NAMES)
    assert all(m["rmse"] == 0 and m["mae"] == 0 and m["r2"] == 1 for m in metrics.values())


def test_metric_values():
    truth = np.tile(np.array([[0.0], [2.0], [0.0], [2.0]]), (1, 15))
    estimate = truth + np.array([[1.0], [-1.0], [1.0], [-1.0]])
    m = recovery_metrics(truth, estimate, np.full(15, 0.5))["b_R"]
    assert m["rmse"] == 1 and m["mae"] == 1 and m["normalized_rmse"] == 2 and m["r2"] == 0


def test_recovery_metrics_with_custom_names():
    truth = np.random.default_rng(1).uniform(1.0, 2.0, size=(50, 5))
    metrics = recovery_metrics(truth, truth, np.abs(truth).mean(axis=0), names=[f"h_{w}" for w in "PQRST"])
    assert list(metrics) == ["h_P", "h_Q", "h_R", "h_S", "h_T"]
    assert all(m["rmse"] == 0 and m["r2"] == 1 for m in metrics.values())


def test_predict_shapes_and_admissible_output(default_box):
    model = ParameterVAE(
        default_box,
        n_samples=128,
        z0=0.0,
        sigma_x=1e-3,
        input_scale=20.0,
        rr_range=(0.6, 1.3),
        encoder_kwargs={"channels": [8, 16], "kernel_size": 5, "hidden": 32},
    )
    params, beats = predict(model, torch.randn(10, 128) * 0.01, torch.linspace(0.6, 1.3, 10), batch_size=4)
    assert params.shape == (10, 15) and beats.shape == (10, 128)
    assert np.all(params >= default_box.low.numpy() - 1e-6) and np.all(params <= default_box.high.numpy() + 1e-6)


def test_recovery_category_boundaries():
    cases = {0.0: "exact", 0.1: "exact", 0.11: "very_accurate", 1.0: "very_accurate", 5.0: "good", 10.0: "moderate", 25.0: "poor", 25.1: "not_recovered", 80.0: "not_recovered"}
    assert {error: recovery_category(error) for error in cases} == cases


def test_recovery_categories_use_the_error_as_a_share_of_the_width():
    truth = np.zeros((4, 15))
    estimate = np.zeros((4, 15))
    estimate[:, 1] = [0.5, 0.5, 0.5, 2.0]
    width = np.full(15, 10.0)
    rows = {row["parameter"]: row for row in recovery_categories(truth, estimate, width)}
    assert rows["theta_P"]["category"] == "exact" and rows["theta_P"]["share_exact"] == 1.0
    assert np.isclose(rows["theta_Q"]["median_error_pct"], 5.0) and rows["theta_Q"]["category"] == "good"
    assert np.isclose(rows["theta_Q"]["share_good"], 0.75) and np.isclose(rows["theta_Q"]["share_poor"], 0.25)
    assert all(np.isclose(sum(v for k, v in row.items() if k.startswith("share_")), 1.0) for row in rows.values())


def test_reconstruction_rmse_is_per_beat():
    x = np.zeros((2, 4), dtype=np.float32)
    reconstruction = np.array([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 4.0]])
    assert np.allclose(reconstruction_rmse(x, reconstruction), [1.0, 2.0])


def test_reconstruction_summary():
    rmse = np.arange(1.0, 101.0)
    summary = reconstruction_summary(rmse)
    assert summary["mean"] == 50.5 and summary["median"] == 50.5
    assert np.isclose(summary["p95"], np.percentile(rmse, 95))


def test_aggregate_over_seeds_uses_the_sample_standard_deviation():
    rows = [
        {"seed": seed, "parameter": name, "r2": value}
        for name, values in (("a", (0.8, 0.9, 1.0)), ("b", (0.5, 0.5, 0.5)))
        for seed, value in enumerate(values)
    ]
    a, b = aggregate_over_seeds(rows, ["parameter"], ["r2"])
    assert [a["parameter"], b["parameter"]] == ["a", "b"] and a["n_seeds"] == 3
    assert np.isclose(a["r2_mean"], 0.9) and np.isclose(a["r2_sd"], 0.1)
    assert b["r2_mean"] == 0.5 and b["r2_sd"] == 0.0


def test_aggregate_over_seeds_with_one_seed_has_no_standard_deviation():
    (entry,) = aggregate_over_seeds([{"seed": 0, "r2": 0.7}], [], ["r2"])
    assert entry["r2_mean"] == 0.7 and math.isnan(entry["r2_sd"])


def test_find_runs(tmp_path):
    for seed in (0, 2):
        (tmp_path / f"seed_{seed}").mkdir()
        (tmp_path / f"seed_{seed}" / "checkpoint.pt").write_bytes(b"")
    (tmp_path / "seed_1").mkdir()
    (tmp_path / "preliminary").mkdir()
    assert list(find_runs(tmp_path)) == [0, 2]
    assert list(find_runs(tmp_path, [2])) == [2]
    with pytest.raises(FileNotFoundError):
        find_runs(tmp_path, [1])
    with pytest.raises(FileNotFoundError):
        find_runs(tmp_path / "preliminary")


def test_refinement_lowers_the_reconstruction_error(default_box):
    model = ParameterVAE(
        default_box,
        n_samples=128,
        z0=0.0,
        sigma_x=1e-3,
        input_scale=20.0,
        rr_range=(0.6, 1.3),
        encoder_kwargs={"channels": [8, 16], "kernel_size": 5, "hidden": 32},
    )
    rr = torch.linspace(0.7, 1.2, 6)
    target = model.latent.from_box(default_box.reference.float()).expand(6, 15) + 0.3
    with torch.no_grad():
        beats = model.decode(target, rr)
    steps, parameters, rmse = refine_parameters(model, beats, rr, steps=100, lr=0.02, record_every=50)
    assert steps == [0, 50, 100] and parameters.shape == (3, 6, 15) and rmse.shape == (3, 6)
    assert rmse[-1].mean() < rmse[0].mean()
