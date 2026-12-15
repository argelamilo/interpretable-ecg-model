import numpy as np
import pandas as pd
import pytest
import torch

from ecg_representation.config import resolve_path
from ecg_representation.generator import GeneratorSettings, r_peak_times, reference_mv_per_unit, simulate
from ecg_representation.leads import INDEPENDENT, LEADS, complete_leads, dependent_lead_residuals
from ecg_representation.parameters import parameter_index
from ecg_representation.ptbxl import (
    QUALITY_FLAGS,
    SUPERCLASSES,
    exclusion_reason,
    fit_window,
    flat_tail_start,
    highpass,
    highpass_tensor,
    load_metadata,
    load_recording,
    r_peaks,
    select_records,
)

FS = 500.0
ROOT = resolve_path("data/ptbxl")


def test_complete_leads_follow_the_limb_lead_formulas():
    x8 = np.random.default_rng(0).standard_normal((3, len(INDEPENDENT), 50))
    x12 = complete_leads(x8)
    lead = {name: x12[:, j] for j, name in enumerate(LEADS)}
    assert np.allclose(lead["III"], lead["II"] - lead["I"])
    assert np.allclose(lead["aVR"], -(lead["I"] + lead["II"]) / 2)
    assert np.allclose(lead["aVL"], lead["I"] - lead["II"] / 2)
    assert np.allclose(lead["aVF"], lead["II"] - lead["I"] / 2)
    for j, name in enumerate(INDEPENDENT):
        assert np.array_equal(lead[name], x8[:, j])


def test_complete_leads_accepts_tensors():
    x8 = torch.randn(len(INDEPENDENT), 20, dtype=torch.float64)
    assert torch.allclose(complete_leads(x8), torch.from_numpy(complete_leads(x8.numpy())))


def test_dependent_lead_residuals_vanish_for_consistent_leads():
    x12 = complete_leads(np.random.default_rng(1).standard_normal((len(INDEPENDENT), 40)))
    for residual in dependent_lead_residuals(x12).values():
        assert np.allclose(residual, 0.0)


@pytest.fixture(scope="module")
def synthetic_recording(reference):
    params = reference.as_vector(torch.float64)
    settings = GeneratorSettings(fs=FS, mv_per_unit=reference_mv_per_unit(params))
    recording = simulate(params, np.array([0.0]), np.array([0.8]), 10.0, settings)
    gains = np.array([1.0, 0.1, -0.8, -1.0, 0.5, 1.0, 1.2, 0.9])
    x12 = complete_leads(gains[:, None] * recording.ecg.numpy()) + 0.3
    expected = r_peak_times(recording)
    return x12, expected[(expected > 0.5) & (expected < 9.5)]


def _all_found(peaks: np.ndarray, expected: np.ndarray) -> bool:
    return len(peaks) == len(expected) + np.sum(peaks / FS <= 0.5) + np.sum(peaks / FS >= 9.5) and np.all(
        _matched(peaks, expected) <= 2.0 / FS
    )


def test_an_artifact_in_one_lead_adds_no_peaks(synthetic_recording):
    x12, expected = synthetic_recording
    t = np.arange(x12.shape[1]) / FS
    artifact = np.where(t >= 2.2, 5.0 * np.exp(-(t - 2.2) / 0.5), 0.0) + np.where(t >= 3.6, 2.0 * np.exp(-(t - 3.6) / 0.3), 0.0)
    noisy = x12.copy()
    noisy[LEADS.index("V1")] += artifact
    assert _all_found(r_peaks(noisy, FS), expected)


def test_tall_t_waves_are_not_counted_as_beats(reference):
    params = reference.as_vector(torch.float64)
    tall = params.clone()
    tall[parameter_index("a_T")] *= 3.0
    settings = GeneratorSettings(fs=FS, mv_per_unit=reference_mv_per_unit(params))
    recording = simulate(tall, np.array([0.0]), np.array([0.8]), 10.0, settings)
    ecg = recording.ecg.numpy()
    expected = r_peak_times(recording)
    expected = expected[(expected > 0.5) & (expected < 9.5)]
    r = int(round(expected[3] * FS))
    assert ecg[r + 75 : r + 200].max() - ecg[r - 50] >= 0.7 * (ecg[r] - ecg[r - 50])
    gains = np.array([1.0, 0.6, -0.8, -1.0, 0.5, 1.0, 1.2, 0.9])
    assert _all_found(r_peaks(complete_leads(gains[:, None] * ecg), FS), expected)


def test_sharp_t_waves_of_half_the_r_height_at_a_fast_rate_are_not_counted_as_beats(reference):
    params = reference.as_vector(torch.float64)
    sharp = params.clone()
    sharp[parameter_index("a_T")] *= 3.0
    sharp[parameter_index("b_T")] *= 0.7
    settings = GeneratorSettings(fs=FS, mv_per_unit=reference_mv_per_unit(params))
    recording = simulate(sharp, np.array([0.0]), np.array([0.55]), 10.0, settings)
    ecg = recording.ecg.numpy()
    expected = r_peak_times(recording)
    expected = expected[(expected > 0.5) & (expected < 9.5)]
    r = int(round(expected[3] * FS))
    ratio = (ecg[r + 40 : r + 140].max() - ecg[r - 40]) / (ecg[r] - ecg[r - 40])
    assert 0.4 <= ratio <= 0.6
    gains = np.array([1.0, 0.6, -0.8, -1.0, 0.5, 1.0, 1.2, 0.9])
    assert _all_found(r_peaks(complete_leads(gains[:, None] * ecg), FS), expected)


def test_low_amplitude_beats_are_kept(synthetic_recording):
    x12, expected = synthetic_recording
    lowered = x12.copy()
    for e in expected[::3]:
        i = int(round(e * FS))
        lowered[:, i - 100 : i + 150] = 0.3 + 0.4 * (lowered[:, i - 100 : i + 150] - 0.3)
    assert _all_found(r_peaks(lowered, FS), expected)


def _matched(peaks: np.ndarray, expected: np.ndarray) -> np.ndarray:
    return np.array([np.min(np.abs(peaks / FS - e)) for e in expected])


def test_r_peaks_find_every_beat_of_a_synthetic_recording(synthetic_recording):
    x12, expected = synthetic_recording
    assert np.all(_matched(r_peaks(x12, FS), expected) <= 2.0 / FS)


def test_r_peaks_do_not_depend_on_lead_polarity(synthetic_recording):
    x12, _ = synthetic_recording
    assert np.array_equal(r_peaks(x12, FS), r_peaks(-x12, FS))


def test_flat_tail_is_found_and_ignored_by_the_peak_detection(synthetic_recording):
    x12, expected = synthetic_recording
    tailed = x12.copy()
    start = tailed.shape[1] - 40
    tailed[:, start:] = 0.123
    assert flat_tail_start(tailed) == start
    assert flat_tail_start(x12) == x12.shape[1]
    peaks = r_peaks(tailed, FS)
    assert peaks.max() < start
    assert np.all(_matched(peaks, expected[expected < start / FS - 0.1]) <= 2.0 / FS)


def test_highpass_removes_an_offset_and_a_slow_drift():
    t = np.arange(5000) / FS
    drift = 0.5 + 0.3 * np.sin(2 * np.pi * 0.05 * t)
    assert np.abs(highpass(drift[None], FS)[0, 1000:4000]).max() < 0.02


@pytest.mark.parametrize("n", [5000, 4951, 101])
def test_highpass_tensor_matches_the_numpy_filter(n):
    x = np.cumsum(np.random.default_rng(n).standard_normal((8, n)), axis=-1)
    expected = highpass(x, FS)
    result = highpass_tensor(torch.from_numpy(x), FS).numpy()
    assert np.abs(result - expected).max() < 1e-10 * np.abs(x).max()


def test_highpass_tensor_has_correct_gradients():
    x = torch.randn(2, 60, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda s: highpass_tensor(s, FS), (x,))


def test_highpass_tensor_removes_a_constant_completely():
    assert highpass_tensor(torch.full((3, 1000), 0.7, dtype=torch.float64), FS).abs().max() < 1e-9


def test_fit_window_spans_the_first_to_the_last_r_peak():
    assert fit_window(np.array([120, 520, 930, 1350]), 4900) == (120, 1351)


def test_fit_window_stops_before_the_flat_tail():
    assert fit_window(np.array([120, 520, 930, 1350]), 1200) == (120, 1200)


def test_fit_window_leaves_a_margin_at_both_edges():
    assert fit_window(np.array([120, 1520, 2930, 4350]), 4900, FS, margin_s=1.0) == (620, 3851)


@pytest.mark.parametrize(
    ("rr", "reason"),
    [
        ([0.8, 0.9], None),
        ([0.8], "fewer than 3 R peaks"),
        ([], "fewer than 3 R peaks"),
        ([0.8, 0.2, 0.9], "RR below 0.25 s"),
        ([2.2, 2.6], "RR above 2.5 s"),
        ([0.25, 2.5], None),
    ],
)
def test_exclusion_reason(rr, reason):
    assert exclusion_reason(np.array(rr)) == reason


def _metadata(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"ecg_id": np.arange(1, n + 1), "fold": rng.integers(1, 11, n), "filename": [f"r{i}" for i in range(n)]})
    for name in SUPERCLASSES:
        table[name] = rng.random(n) < 0.4
    for flag in QUALITY_FLAGS:
        table[flag] = rng.random(n) < 0.1
    return table


def test_select_records_takes_distinct_records_with_the_class_present():
    metadata = _metadata()
    selected = select_records(metadata, per_class=4, seed=0)
    assert len(selected) == 4 * len(SUPERCLASSES)
    assert selected["ecg_id"].is_unique
    assert selected["fold"].between(1, 8).all()
    assert not selected["pacemaker"].any()
    for name, group in selected.groupby("selected_for"):
        assert group[name].all()


def test_select_records_is_reproducible():
    metadata = _metadata()
    assert select_records(metadata, 4, seed=3)["ecg_id"].tolist() == select_records(metadata, 4, seed=3)["ecg_id"].tolist()


@pytest.mark.skipif(not (ROOT / "ptbxl_database.csv").exists(), reason="PTB-XL not available")
def test_first_recording_has_twelve_leads_and_ten_seconds():
    metadata = load_metadata(ROOT)
    signal, fs = load_recording(ROOT, metadata["filename"].iloc[0])
    assert signal.shape == (12, 5000) and fs == 500.0
    assert np.isfinite(signal).all()
