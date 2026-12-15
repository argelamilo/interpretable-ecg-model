import math

import numpy as np
import pytest
import torch

from ecg_representation.generator import (
    GeneratorSettings,
    HeartRateProcess,
    r_peak_times,
    reference_mv_per_unit,
    rr_process,
    rr_series,
    rhythm_omega,
    rhythm_phase,
    simulate,
    simulate_peaks,
    simulate_rhythm,
)

CONSTANT_T = np.array([0.0])
FS = 500.0
IRREGULAR_RR_S = (0.8, 0.25, 2.5, 0.6, 0.3, 0.9, 0.35, 0.95, 0.5, 1.1, 0.4)


def _constant(rr: float) -> np.ndarray:
    return np.array([rr])


@pytest.fixture(scope="module")
def params(reference):
    return reference.as_vector(torch.float64)


@pytest.fixture(scope="module")
def mv_per_unit(params):
    return reference_mv_per_unit(params)


def test_rr_process_matches_the_requested_mean_and_std():
    process = HeartRateProcess(hr_mean=60.0, hr_std=5.0)
    rr = rr_process(256, process, np.random.default_rng(0))
    assert rr.mean() == pytest.approx(1.0, abs=1e-9)
    assert rr.std(ddof=1) == pytest.approx(60.0 * 5.0 / 60.0**2, rel=1e-9)


def test_rr_process_is_reproducible_and_depends_on_the_seed():
    process = HeartRateProcess()
    first = rr_process(128, process, np.random.default_rng(3))
    assert np.array_equal(first, rr_process(128, process, np.random.default_rng(3)))
    assert not np.allclose(first, rr_process(128, process, np.random.default_rng(4)))


def test_rr_process_without_variability_is_constant():
    rr = rr_process(64, HeartRateProcess(hr_mean=50.0, hr_std=0.0), np.random.default_rng(0))
    assert np.allclose(rr, 1.2)


def test_rr_process_rejects_invalid_lengths():
    with pytest.raises(ValueError):
        rr_process(7, HeartRateProcess(), np.random.default_rng(0))


def test_reference_beat_spans_the_paper_voltage_range(params, mv_per_unit):
    recording = simulate(params, CONSTANT_T, _constant(1.0), 10.0, GeneratorSettings(mv_per_unit=mv_per_unit))
    beat = recording.ecg[recording.t >= 9.0]
    assert float(beat.max() - beat.min()) == pytest.approx(1.6, rel=1e-9)
    assert float(beat.max()) == pytest.approx(1.2, abs=0.15)


def test_constant_rate_is_periodic(params):
    recording = simulate(params, CONSTANT_T, _constant(0.8), 12.0, GeneratorSettings())
    n = int(round(0.8 * 500))
    last, previous = recording.ecg[-n:], recording.ecg[-2 * n : -n]
    assert float((last - previous).abs().max()) < 1e-4 * float(last.abs().max())


def test_halving_the_step_does_not_change_the_signal(params):
    coarse = simulate(params, CONSTANT_T, _constant(1.0), 3.0, GeneratorSettings(fs=500.0))
    fine = simulate(params, CONSTANT_T, _constant(1.0), 3.0, GeneratorSettings(fs=1000.0))
    assert torch.allclose(coarse.ecg, fine.ecg[::2], atol=1e-3 * float(fine.ecg.abs().max()))


def test_r_peaks_follow_the_rr_interval(params):
    recording = simulate(params, CONSTANT_T, _constant(1.2), 20.0, GeneratorSettings(fs=250.0))
    peaks = r_peak_times(recording)
    assert len(peaks) >= 15
    assert np.allclose(np.diff(peaks), 1.2, atol=2e-3)


def test_r_peaks_follow_a_given_rhythm(params):
    rr_times, rr_values = np.array([0.0, 4.0, 8.0]), np.array([0.8, 1.2, 0.8])
    recording = simulate(params, rr_times, rr_values, 8.0, GeneratorSettings())
    intervals = np.diff(r_peak_times(recording))
    assert intervals.min() < 1.0 and intervals.max() > 1.1


def test_heart_rate_variability_changes_the_intervals(params):
    rr_times, rr_values = rr_series(40.0, HeartRateProcess(hr_std=5.0), np.random.default_rng(1))
    recording = simulate(params, rr_times, rr_values, 40.0, GeneratorSettings(fs=250.0))
    assert np.std(np.diff(r_peak_times(recording))) > 0.03


def test_baseline_has_the_filtered_amplitude(params):
    flat = params.clone()
    flat[5:10] = 0.0
    settings = GeneratorSettings(fs=100.0, baseline_mv=0.15, respiration_hz=0.25)
    recording = simulate(flat, CONSTANT_T, _constant(1.0), 40.0, settings)
    tail = recording.ecg[recording.t > 20.0]
    expected = 0.15 / math.sqrt(1.0 + (2 * math.pi * 0.25) ** 2)
    assert 0.5 * float(tail.max() - tail.min()) == pytest.approx(expected, rel=0.02)


def test_noise_has_the_requested_level(params):
    clean = simulate(params, CONSTANT_T, _constant(1.0), 10.0, GeneratorSettings())
    noisy = simulate(params, CONSTANT_T, _constant(1.0), 10.0, GeneratorSettings(noise_mv=0.025), np.random.default_rng(0))
    assert float((noisy.ecg - clean.ecg).std()) == pytest.approx(0.025, rel=0.1)


def test_noise_needs_a_random_generator(params):
    with pytest.raises(ValueError):
        simulate(params, CONSTANT_T, _constant(1.0), 1.0, GeneratorSettings(noise_mv=0.01))


@pytest.mark.parametrize("tau", [0.5, 0.2, 0.1])
def test_a_shorter_time_constant_changes_the_beat(params, tau):
    base = simulate(params, CONSTANT_T, _constant(1.0), 6.0, GeneratorSettings())
    short = simulate(params, CONSTANT_T, _constant(1.0), 6.0, GeneratorSettings(tau=tau))
    assert not torch.allclose(base.ecg, short.ecg, atol=1e-4)
    assert torch.isfinite(short.ecg).all()


def test_batch_matches_single_simulations(params):
    batch = torch.stack([params, params * torch.cat([torch.ones(5), 1.2 * torch.ones(10)]).double()])
    together = simulate(batch, CONSTANT_T, _constant(1.0), 2.0, GeneratorSettings())
    for i in range(2):
        alone = simulate(batch[i], CONSTANT_T, _constant(1.0), 2.0, GeneratorSettings())
        assert torch.allclose(together.ecg[i], alone.ecg)


def test_gradient_matches_finite_differences(params):
    settings = GeneratorSettings(fs=100.0)
    p = params.clone().requires_grad_(True)
    loss = simulate(p, CONSTANT_T, _constant(1.0), 1.5, settings).ecg.pow(2).sum()
    (grad,) = torch.autograd.grad(loss, p)
    eps = 1e-6
    for j in (0, 7, 12):
        step = torch.zeros_like(params)
        step[j] = eps
        up = simulate(params + step, CONSTANT_T, _constant(1.0), 1.5, settings).ecg.pow(2).sum()
        down = simulate(params - step, CONSTANT_T, _constant(1.0), 1.5, settings).ecg.pow(2).sum()
        assert float(grad[j]) == pytest.approx(float(up - down) / (2 * eps), rel=1e-4, abs=1e-10)


def _peaks(rr_s, first_s: float = 0.3, fs: float = FS) -> np.ndarray:
    return np.round((first_s + np.concatenate([[0.0], np.cumsum(rr_s)])) * fs).astype(int)


def _shared_timing(theta: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.cat([theta.expand(a.shape[0], -1), a, b], dim=-1)


def test_rhythm_omega_repeats_the_first_interval_during_the_warm_up():
    omega, start = rhythm_omega(np.array([100, 400, 600]), 1000, FS, warmup_s=1.0)
    assert start == 100 - 2 * 300
    assert len(omega) == 1000 - 1 - start
    assert np.allclose(omega[: 400 - start], 2 * np.pi * FS / 300)
    assert np.allclose(omega[400 - start :], 2 * np.pi * FS / 200)


def test_rhythm_needs_increasing_peaks(params):
    with pytest.raises(ValueError):
        simulate_rhythm(params, np.array([100]), 1000, GeneratorSettings())
    with pytest.raises(ValueError):
        simulate_rhythm(params, np.array([300, 100]), 1000, GeneratorSettings())


def test_rhythm_is_simulated_without_baseline_and_noise(params):
    with pytest.raises(ValueError):
        simulate_rhythm(params, np.array([100, 500]), 1000, GeneratorSettings(baseline_mv=0.15))


def test_the_phase_origin_falls_on_every_given_r_peak(params):
    peaks = _peaks(IRREGULAR_RR_S)
    n = int(peaks[-1] + 0.6 * FS)
    recording = simulate_rhythm(params, peaks, n, GeneratorSettings(), warmup_s=2.0)
    crossings = r_peak_times(recording)
    inside = crossings[(crossings > peaks[0] / FS - 0.1) & (crossings < peaks[-1] / FS + 0.1)]
    assert len(inside) == len(peaks)
    assert np.abs(inside - peaks / FS).max() < 0.2e-3


def test_a_constant_rhythm_matches_the_paper_generator(params, mv_per_unit):
    settings = GeneratorSettings(mv_per_unit=mv_per_unit)
    peaks = np.arange(0, 5000, 400)
    rhythm = simulate_rhythm(params, peaks, 5000, settings)
    paper = simulate(params, CONSTANT_T, _constant(0.8), 4999 / FS, settings)
    assert torch.allclose(rhythm.ecg, paper.ecg, atol=1e-9)


def test_rk4_error_falls_at_fourth_order(params, mv_per_unit):
    settings = GeneratorSettings(mv_per_unit=mv_per_unit)
    peaks = _peaks((0.4,) * 7)
    n = int(peaks[-1] + 0.3 * FS)
    finest = simulate_rhythm(params, peaks, n, settings, substeps=8).ecg
    coarse = float((simulate_rhythm(params, peaks, n, settings, substeps=1).ecg - finest).abs().max())
    halved = float((simulate_rhythm(params, peaks, n, settings, substeps=2).ecg - finest).abs().max())
    assert coarse / halved > 10.0


def test_the_sampling_step_is_accurate_at_a_typical_rate(params, mv_per_unit):
    settings = GeneratorSettings(mv_per_unit=mv_per_unit)
    peaks = _peaks((0.8,) * 6)
    n = int(peaks[-1] + 0.5 * FS)
    coarse = simulate_rhythm(params, peaks, n, settings).ecg
    fine = simulate_rhythm(params, peaks, n, settings, substeps=4).ecg
    assert float((coarse - fine).abs().max()) < 5e-3


@pytest.mark.parametrize("tau", [1.0, 0.1])
def test_a_long_warm_up_removes_the_initial_transient(params, mv_per_unit, tau):
    settings = GeneratorSettings(tau=tau, mv_per_unit=mv_per_unit)
    peaks = _peaks((0.9, 0.8, 1.0, 0.85, 0.95))
    n = int(peaks[-1] + 0.5 * FS)
    reference = simulate_rhythm(params, peaks, n, settings, warmup_s=20.0 * tau).ecg

    def error(warmup_s: float) -> float:
        return float((simulate_rhythm(params, peaks, n, settings, warmup_s=warmup_s).ecg - reference).abs().max())

    assert error(10.0 * tau) < 1e-3
    assert error(10.0 * tau) < error(2.0 * tau)


def test_leads_share_the_phase_and_only_respond_to_their_own_amplitudes(params):
    theta, a, b = params[:5], params[5:10], params[10:]
    gains = torch.linspace(-1.0, 1.5, 8, dtype=torch.float64)[:, None]
    batch = _shared_timing(theta, gains * a, b.expand(8, -1).clone())
    peaks = _peaks((0.7, 0.9, 0.6))
    n = int(peaks[-1] + 0.3 * FS)
    together = simulate_rhythm(batch, peaks, n, GeneratorSettings())
    assert torch.equal(together.phase[0].expand_as(together.phase), together.phase)
    changed = batch.clone()
    changed[3, 7] *= 2.0
    other = simulate_rhythm(changed, peaks, n, GeneratorSettings())
    differs = (other.ecg - together.ecg).abs().amax(dim=-1) > 0
    assert differs.tolist() == [j == 3 for j in range(8)]


def test_gradient_with_a_recorded_rhythm_matches_finite_differences(params):
    settings = GeneratorSettings(fs=100.0)
    peaks = _peaks((0.7, 0.55, 0.9, 0.6), first_s=0.2, fs=100.0)
    n = int(peaks[-1] + 30)
    gains = torch.linspace(-1.0, 1.5, 8, dtype=torch.float64)[:, None]
    a, b = gains * params[5:10], params[10:].expand(8, -1).clone()

    def loss(theta: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return simulate_rhythm(_shared_timing(theta, a, b), peaks, n, settings, warmup_s=0.5).ecg.pow(2).sum()

    theta = params[:5].clone().requires_grad_(True)
    a_var, b_var = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
    grad_theta, grad_a, grad_b = torch.autograd.grad(loss(theta, a_var, b_var), (theta, a_var, b_var))
    eps = 1e-6
    for position, grad, index in ((0, grad_theta, (2,)), (1, grad_a, (4, 2)), (2, grad_b, (1, 4))):
        up = [params[:5].clone(), a.clone(), b.clone()]
        down = [params[:5].clone(), a.clone(), b.clone()]
        up[position][index] += eps
        down[position][index] -= eps
        numeric = float(loss(*up) - loss(*down)) / (2 * eps)
        assert float(grad[index]) == pytest.approx(numeric, rel=1e-5, abs=1e-9)


def test_rhythm_phase_is_zero_on_every_given_r_peak():
    peaks = _peaks(IRREGULAR_RR_S)
    n = int(peaks[-1] + 0.6 * FS)
    phase, omega = rhythm_phase(peaks, n, FS, substeps=2)
    assert len(omega) == 2 * (n - 1)
    assert np.abs(np.remainder(phase[4 * peaks] + np.pi, 2 * np.pi) - np.pi).max() < 1e-9


@pytest.mark.parametrize("tau", [1.0, 0.1])
def test_the_vectorized_solver_matches_the_rk4_loop(params, mv_per_unit, tau):
    settings = GeneratorSettings(tau=tau, mv_per_unit=mv_per_unit)
    peaks = _peaks(IRREGULAR_RR_S)
    n = int(peaks[-1] + 0.6 * FS)
    loop = simulate_rhythm(params, peaks, n, settings, warmup_s=2.0).ecg
    fast = simulate_peaks(params, peaks, n, settings, z_start_mv=float(loop[0]), rate_scaled=False).ecg
    assert float((fast - loop).abs().max()) < 1e-4


def test_vectorized_rk4_error_falls_at_fourth_order(params, mv_per_unit):
    settings = GeneratorSettings(mv_per_unit=mv_per_unit)
    peaks = _peaks((0.4,) * 7)
    n = int(peaks[-1] + 0.3 * FS)
    finest = simulate_peaks(params, peaks, n, settings, substeps=8).ecg
    coarse = float((simulate_peaks(params, peaks, n, settings, substeps=1).ecg - finest).abs().max())
    halved = float((simulate_peaks(params, peaks, n, settings, substeps=2).ecg - finest).abs().max())
    assert coarse / halved > 10.0


def test_vectorized_sampling_step_is_accurate_at_a_typical_rate(params, mv_per_unit):
    settings = GeneratorSettings(mv_per_unit=mv_per_unit)
    peaks = _peaks((0.8,) * 6)
    n = int(peaks[-1] + 0.5 * FS)
    coarse = simulate_peaks(params, peaks, n, settings).ecg
    fine = simulate_peaks(params, peaks, n, settings, substeps=4).ecg
    assert float((coarse - fine).abs().max()) < 5e-3


@pytest.mark.parametrize("tau", [1.0, 0.1])
def test_the_starting_value_decays_with_the_time_constant(params, mv_per_unit, tau):
    settings = GeneratorSettings(tau=tau, mv_per_unit=mv_per_unit)
    peaks = _peaks((0.9, 0.7, 1.1, 0.8))
    n = int(peaks[-1] + 0.5 * FS)
    zero = simulate_peaks(params, peaks, n, settings)
    shifted = simulate_peaks(params, peaks, n, settings, z_start_mv=0.3)
    expected = 0.3 * torch.exp(-zero.t / tau)
    assert torch.allclose(shifted.ecg - zero.ecg, expected, rtol=1e-6, atol=1e-12)


def test_rate_scaling_has_no_effect_at_one_beat_per_second(params, mv_per_unit):
    settings = GeneratorSettings(mv_per_unit=mv_per_unit)
    peaks = np.arange(150, 5000, 500)
    scaled = simulate_peaks(params, peaks, 4000, settings).ecg
    unscaled = simulate_peaks(params, peaks, 4000, settings, rate_scaled=False).ecg
    assert torch.allclose(scaled, unscaled, rtol=0.0, atol=1e-12)


def test_rate_scaling_removes_the_baseline_steps_between_beats(params, mv_per_unit):
    settings = GeneratorSettings(tau=1e6, mv_per_unit=mv_per_unit)
    peaks = _peaks((0.5, 1.2) * 4)
    n = int(peaks[-1] + 0.3 * FS)

    middles = (peaks[:-1] + peaks[1:]) // 2

    def spread_between_beats(rate_scaled: bool) -> float:
        ecg = simulate_peaks(params, peaks, n, settings, rate_scaled=rate_scaled).ecg.numpy()
        return float(np.ptp(ecg[middles]))

    assert spread_between_beats(True) < 1e-3
    assert spread_between_beats(False) > 5e-2


def test_gradient_of_the_vectorized_solver_matches_finite_differences(params):
    settings = GeneratorSettings(fs=100.0)
    peaks = _peaks((0.7, 0.55, 0.9, 0.6), first_s=0.2, fs=100.0)
    n = int(peaks[-1] + 30)
    gains = torch.linspace(-1.0, 1.5, 8, dtype=torch.float64)[:, None]
    values = [params[:5].clone(), gains * params[5:10], params[10:].expand(8, -1).clone(), torch.linspace(-0.2, 0.2, 8, dtype=torch.float64)]

    def loss(theta: torch.Tensor, a: torch.Tensor, b: torch.Tensor, z_start: torch.Tensor) -> torch.Tensor:
        return simulate_peaks(_shared_timing(theta, a, b), peaks, n, settings, z_start_mv=z_start).ecg.pow(2).sum()

    leaves = [v.clone().requires_grad_(True) for v in values]
    grads = torch.autograd.grad(loss(*leaves), leaves)
    eps = 1e-6
    for position, index in ((0, (2,)), (1, (4, 2)), (2, (1, 4)), (3, (5,))):
        up = [v.clone() for v in values]
        down = [v.clone() for v in values]
        up[position][index] += eps
        down[position][index] -= eps
        numeric = float(loss(*up) - loss(*down)) / (2 * eps)
        assert float(grads[position][index]) == pytest.approx(numeric, rel=1e-5, abs=1e-9)


def test_non_positive_widths_are_rejected(params):
    bad = params.clone()
    bad[10] = 0.0
    with pytest.raises(ValueError):
        simulate(bad, CONSTANT_T, _constant(1.0), 1.0, GeneratorSettings())
