"""The dynamical model: decoder against an RK4 solution of the z equation, grid, batching, gradients."""

import math

import numpy as np
import pytest
import torch

from ecg_representation.generator import (
    DynamicalECGGenerator,
    generate_beat,
    phase_grid,
    wave_extrema,
    wrap_phase,
)
from ecg_representation.parameters import unpack_parameters
from ecg_representation.sampling import sample_joint

OMEGA = 2 * math.pi  # RR = 1 s
N = 512


@pytest.fixture(scope="module")
def z_ref(reference):
    return reference.as_vector(torch.float64)


@pytest.fixture(scope="module")
def phase():
    return phase_grid(N, dtype=torch.float64)


def test_phase_grid():
    g = phase_grid(8, dtype=torch.float64)
    assert g[0].item() == pytest.approx(-math.pi) and g[-1].item() < math.pi
    assert torch.allclose(torch.diff(g), torch.full((7,), 2 * math.pi / 8, dtype=torch.float64))
    assert g[4].item() == 0.0  # phase origin in the middle
    with pytest.raises(ValueError):
        phase_grid(1)


def test_wrap_phase():
    x = torch.tensor([0.0, math.pi, -math.pi, 3 * math.pi / 2, 7.0], dtype=torch.float64)
    w = wrap_phase(x)
    assert ((w >= -math.pi) & (w < math.pi)).all()
    assert torch.allclose(torch.cos(w), torch.cos(x)) and torch.allclose(torch.sin(w), torch.sin(x), atol=1e-12)


def _rk4_z_beat(z, omega, n_samples, z0, settle_s=12.0, steps_per_sample=2):
    theta, a, b = (t.numpy() for t in unpack_parameters(z))
    cycle = 2 * math.pi / omega
    steps_per_cycle = n_samples * steps_per_sample
    h = cycle / steps_per_cycle
    n_settle = math.ceil(settle_s / cycle) * steps_per_cycle

    def derivative(phase, value):
        d = (phase - theta + math.pi) % (2 * math.pi) - math.pi
        return -(a * d * np.exp(-(d**2) / (2 * b**2))).sum() - (value - z0)

    value, beat = z0, []
    for step in range(n_settle + n_samples * steps_per_sample):
        if step >= n_settle and (step - n_settle) % steps_per_sample == 0:
            beat.append(value)
        phase = -math.pi + omega * h * step
        k1 = derivative(phase, value)
        k2 = derivative(phase + 0.5 * omega * h, value + 0.5 * h * k1)
        k3 = derivative(phase + 0.5 * omega * h, value + 0.5 * h * k2)
        k4 = derivative(phase + omega * h, value + h * k3)
        value += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return torch.tensor(beat, dtype=torch.float64)


@pytest.mark.parametrize("rr, narrow", [(0.6, False), (1.0, False), (1.3, False), (0.6, True)])
def test_fft_matches_rk4_z_equation(z_ref, default_box, phase, rr, narrow):
    omega = 2 * math.pi / rr
    sampled = sample_joint(default_box, 1, torch.Generator().manual_seed(1))[0]
    narrowest = z_ref.clone()
    narrowest[10:15] *= 0.8
    for z in (narrowest,) if narrow else (z_ref, sampled):
        integrated = _rk4_z_beat(z, omega, N, 0.1)
        decoded = generate_beat(z, phase, omega, 0.1)
        assert (decoded - integrated).abs().max() <= 1e-4 * (decoded - 0.1).abs().max()


def test_per_beat_omega_reproduces_scalar_omega_exactly(z_ref, phase):
    z = z_ref.repeat(3, 1)
    per_beat = generate_beat(z, phase, torch.full((3,), OMEGA, dtype=torch.float64))
    assert torch.equal(per_beat, generate_beat(z, phase, OMEGA))
    assert torch.equal(per_beat[0], generate_beat(z_ref, phase, OMEGA))


def test_beats_with_different_rr_in_one_batch_are_independent(z_ref, phase):
    omega = 2 * math.pi / torch.tensor([0.6, 1.2], dtype=torch.float64)
    together = generate_beat(z_ref.repeat(2, 1), phase, omega)
    for k in range(2):
        assert torch.allclose(together[k], generate_beat(z_ref, phase, float(omega[k])), atol=1e-12)


def test_superposition(z_ref, phase):
    single = z_ref.repeat(5, 1)
    for i in range(5):
        single[i, 5:10] = 0.0
        single[i, 5 + i] = z_ref[5 + i]
    summed = generate_beat(single, phase, OMEGA).sum(dim=0)
    assert torch.allclose(summed, generate_beat(z_ref, phase, OMEGA), rtol=0.0, atol=1e-12)


def test_mean_of_the_beat_is_z0(z_ref, phase):
    assert generate_beat(z_ref, phase, OMEGA, 0.3).mean().item() == pytest.approx(0.3, abs=1e-12)


def test_reference_beat_has_the_r_wave_at_the_phase_origin(z_ref, phase):
    beat = generate_beat(z_ref, phase, OMEGA)
    assert abs(phase[beat.argmax()].item()) <= 2 * math.pi / N


def test_shifting_all_positions_rolls_the_beat(z_ref, phase):
    k = 10
    shifted = z_ref.clone()
    shifted[:5] += 2 * math.pi / N * k
    expected = torch.roll(generate_beat(z_ref, phase, OMEGA), k)
    assert torch.allclose(generate_beat(shifted, phase, OMEGA), expected, atol=1e-12)


def test_batch_matches_individual(z_ref, phase):
    g = torch.Generator().manual_seed(0)
    zs = z_ref.repeat(4, 1)
    zs[:, 5:15] *= 1 + 0.2 * (2 * torch.rand(4, 10, generator=g, dtype=torch.float64) - 1)
    out = generate_beat(zs, phase, OMEGA)
    assert out.shape == (4, N)
    for k in range(4):
        assert torch.allclose(out[k], generate_beat(zs[k], phase, OMEGA))


def test_input_validation(z_ref, phase):
    with pytest.raises(ValueError, match="omega"):
        generate_beat(z_ref, phase, 0.0)
    with pytest.raises(ValueError, match="phase"):
        generate_beat(z_ref, phase.float(), OMEGA)
    with pytest.raises(ValueError, match="grid"):
        generate_beat(z_ref, torch.linspace(-3.0, 3.0, N, dtype=torch.float64), OMEGA)
    with pytest.raises(ValueError, match="omega"):
        generate_beat(z_ref.repeat(2, 1), phase, torch.ones(3, dtype=torch.float64))
    bad = z_ref.clone()
    bad[12] = -0.1
    with pytest.raises(ValueError, match="positive"):
        generate_beat(bad, phase, OMEGA)


def test_gradcheck_wrt_parameters(z_ref):
    p = phase_grid(64, dtype=torch.float64)
    z = z_ref.clone().unsqueeze(0).repeat(2, 1).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda zz: generate_beat(zz, p, OMEGA, validate=False), (z,), eps=1e-6, atol=1e-6)


def test_every_parameter_influences_the_beat(z_ref, phase):
    jac = torch.autograd.functional.jacobian(lambda zz: generate_beat(zz, phase, OMEGA, validate=False), z_ref)
    assert jac.shape == (N, 15) and torch.isfinite(jac).all()
    assert (jac.norm(dim=0) > 1e-6).all()


def test_float32_matches_float64(z_ref, phase):
    out64 = generate_beat(z_ref, phase, OMEGA)
    out32 = generate_beat(z_ref.float(), phase.float(), OMEGA)
    assert torch.allclose(out32.double(), out64, atol=1e-6)


def test_generator_module_has_no_trainable_parameters(z_ref, phase):
    gen = DynamicalECGGenerator(N, dtype=torch.float64)
    assert len(list(gen.parameters())) == 0
    assert torch.allclose(gen(z_ref.repeat(2, 1), OMEGA)[0], generate_beat(z_ref, phase, OMEGA))


def test_table_i_times_are_the_wave_centres_at_rr_1_2(reference):
    centres = torch.tensor(reference.theta, dtype=torch.float64) * 1.2 / (2 * math.pi)
    assert torch.allclose(centres, torch.tensor(reference.time_s, dtype=torch.float64), atol=1e-12)


def test_reference_beat_at_rr_1_2_has_ordered_extrema_within_one_width_of_table_i(z_ref, phase):
    beat = generate_beat(z_ref, phase, 2 * math.pi / 1.2)
    theta, a, b = unpack_parameters(z_ref)
    extrema = wave_extrema(beat, phase, z_ref)
    assert (torch.diff(extrema) > 0).all()
    assert ((extrema - theta).abs() <= b).all()
    assert phase[beat.argmax()] == extrema[2]
    step = 2 * math.pi / N
    for position, sign in zip(extrema.tolist(), torch.sign(a).tolist()):
        k = round((position + math.pi) / step)
        assert sign * (beat[k] - beat[k - 1]) >= 0 and sign * (beat[k] - beat[(k + 1) % N]) >= 0


def test_phase_difference_is_centred_on_each_wave_across_the_wrap(z_ref):
    theta, _, _ = unpack_parameters(z_ref)
    delta = torch.linspace(-3.0, 3.0, 121, dtype=torch.float64)
    angle = wrap_phase(theta.unsqueeze(1) + delta)
    assert torch.allclose(wrap_phase(angle - theta.unsqueeze(1)), delta.expand(5, -1), atol=1e-12)


def test_rr_scales_amplitude_and_qt_as_in_the_model(z_ref, phase):
    rr = torch.tensor([0.6, 0.8, 1.0, 1.2], dtype=torch.float64)
    beats = generate_beat(z_ref.repeat(4, 1), phase, 2 * math.pi / rr)
    scaled = (beats.max(dim=-1).values - beats.min(dim=-1).values) / rr
    assert ((scaled / scaled.mean() - 1).abs() < 0.05).all()
    extrema = [wave_extrema(beat, phase, z_ref) for beat in beats]
    qt = torch.stack([(e[4] - e[1]) * r for e, r in zip(extrema, rr)])
    assert torch.corrcoef(torch.stack([rr, qt]))[0, 1] > 0.999
