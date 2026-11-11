"""Mathematical correctness, batching, constraints and differentiability of the generator."""

import math

import pytest
import torch

from ecg_representation.generator import (
    DynamicalECGGenerator,
    component_waveforms,
    generate_beat,
    load_reference_parameters,
    parameter_index,
    peak_amplitude,
    phase_grid,
    wrap_phase,
)

OMEGA = 2 * math.pi  # RR = 1 s
N = 512


@pytest.fixture(scope="module")
def ref():
    return load_reference_parameters()


@pytest.fixture(scope="module")
def z_ref(ref):
    return ref.as_vector(torch.float64)


@pytest.fixture(scope="module")
def phase():
    return phase_grid(N, dtype=torch.float64)


def eq6_reference_implementation(z, phase, omega, z0=0.0):
    """Straightforward scalar loop over Eq. (6), used as an independent oracle."""
    out = torch.full_like(phase, z0)
    for i in range(5):
        th, a, b = z[i].item(), z[5 + i].item(), z[10 + i].item()
        for k, p in enumerate(phase.tolist()):
            d = math.remainder(p - th, 2 * math.pi)  # centred representative in [-pi, pi]
            out[k] += a * b**2 / omega * math.exp(-d * d / (2 * b * b))
    return out


# ----------------------------------------------------------------- phase utilities
def test_phase_grid():
    g = phase_grid(8, dtype=torch.float64)
    assert g[0].item() == pytest.approx(-math.pi)
    assert g[-1].item() < math.pi
    assert torch.allclose(torch.diff(g), torch.full((7,), 2 * math.pi / 8, dtype=torch.float64))
    assert (g == 0).any()  # even N contains the R position exactly
    with pytest.raises(ValueError):
        phase_grid(1)


def test_wrap_phase():
    x = torch.tensor([0.0, math.pi, -math.pi, 3 * math.pi / 2, -3 * math.pi / 2, 7.0], dtype=torch.float64)
    w = wrap_phase(x)
    assert ((w >= -math.pi) & (w < math.pi)).all()
    assert torch.allclose(torch.cos(w), torch.cos(x)) and torch.allclose(torch.sin(w), torch.sin(x), atol=1e-12)
    assert w[3].item() == pytest.approx(-math.pi / 2)


# ----------------------------------------------------------------- Eq. 6 correctness
def test_matches_independent_eq6_oracle(z_ref, phase):
    out = generate_beat(z_ref, phase, OMEGA, z0=0.3)
    expected = eq6_reference_implementation(z_ref, phase, OMEGA, z0=0.3)
    assert torch.allclose(out, expected, atol=1e-14)


def test_single_component_is_gaussian_with_analytic_peak(z_ref, phase):
    comps = component_waveforms(z_ref, phase, OMEGA)
    assert comps.shape == (5, N)
    k0 = int(torch.argmin(torch.abs(phase)))  # theta = 0 -> R event
    r = comps[2]
    assert r[k0].item() == pytest.approx(30.0 * 0.1**2 / OMEGA)
    assert r.max().item() == pytest.approx(r[k0].item())
    # symmetric around theta_R = 0 (grid is symmetric except for -pi)
    assert torch.allclose(r[1:k0].flip(0), r[k0 + 1 :], atol=1e-15)
    # value one width away equals peak * exp(-1/2)
    one_b = 0.1
    val = 30.0 * 0.1**2 / OMEGA * math.exp(-0.5)
    single = component_waveforms(z_ref, torch.tensor([one_b], dtype=torch.float64), OMEGA, validate=False)
    assert single[2, 0].item() == pytest.approx(val)


def test_beat_is_sum_of_components_plus_baseline(z_ref, phase):
    comps = component_waveforms(z_ref, phase, OMEGA)
    assert torch.allclose(generate_beat(z_ref, phase, OMEGA, 0.1), comps.sum(0) + 0.1)


def test_peak_amplitude_helper(z_ref):
    a, b = z_ref[5:10], z_ref[10:15]
    assert torch.allclose(peak_amplitude(a, b, OMEGA), a * b**2 / OMEGA)


def test_periodicity_across_wrap(z_ref):
    """Beat is continuous on the circle: theta and theta + 2 pi give identical values."""
    p = torch.linspace(-3.0, 3.0, 101, dtype=torch.float64)
    assert torch.allclose(generate_beat(z_ref, p, OMEGA), generate_beat(z_ref, p + 2 * math.pi, OMEGA, validate=False))


def test_wrap_gives_symmetric_bump_for_event_near_boundary(z_ref):
    """A wave close to -pi must spill over to +pi (this is why dtheta is centred)."""
    z = z_ref.clone()
    z[0] = -math.pi + 0.05  # move P near the cycle boundary
    p = torch.tensor([-math.pi + 0.05 - 0.2, -math.pi + 0.05 + 0.2], dtype=torch.float64)
    p = wrap_phase(p)
    comps = component_waveforms(z, p, OMEGA)
    assert comps[0, 0].item() == pytest.approx(comps[0, 1].item())


def test_linearity_in_a_and_scaling_in_omega_and_b(z_ref, phase):
    comps = component_waveforms(z_ref, phase, OMEGA)
    # a_i -> 1.2 a_i scales only component i by 1.2
    z = z_ref.clone()
    z[parameter_index("a_T")] *= 1.2
    c2 = component_waveforms(z, phase, OMEGA)
    assert torch.allclose(c2[4], 1.2 * comps[4])
    assert torch.allclose(c2[:4], comps[:4])
    # omega -> 2 omega halves everything
    assert torch.allclose(component_waveforms(z_ref, phase, 2 * OMEGA), comps / 2)
    # b_i -> 1.2 b_i: peak scales by 1.44, value at fixed |dtheta| = new b drops by exp(-1/2)
    z = z_ref.clone()
    z[parameter_index("b_P")] *= 1.2
    c3 = component_waveforms(z, phase, OMEGA)
    assert c3[0].max().item() == pytest.approx(1.44 * comps[0].max().item(), rel=1e-3)
    assert (c3[0].abs() >= comps[0].abs() - 1e-15).all()  # wider bump dominates pointwise (same sign)


def test_theta_shift_translates_component(z_ref, phase):
    k = 10  # shift by exactly k grid steps
    shift = 2 * math.pi / N * k
    z = z_ref.clone()
    z[parameter_index("theta_T")] += shift
    c = component_waveforms(z, phase, OMEGA)[4]
    c_ref = component_waveforms(z_ref, phase, OMEGA)[4]
    assert torch.allclose(c, torch.roll(c_ref, k), atol=1e-14)


def test_reference_beat_is_plausible_pqrst(z_ref, phase):
    beat = generate_beat(z_ref, phase, OMEGA)
    k_r = int(torch.argmax(beat))
    assert abs(phase[k_r].item()) < 1e-12, "R peak must be the global max at theta = 0"
    # Q, S minima negative; P, T maxima positive; ordered.
    def ext(lo, hi, fn):
        m = (phase > lo) & (phase < hi)
        idx = torch.nonzero(m).squeeze(1)
        j = idx[fn(beat[m])]
        return phase[j].item(), beat[j].item()
    p = ext(-1.5, -0.6, torch.argmax)
    q = ext(-0.5, -0.05, torch.argmin)
    s = ext(0.05, 0.5, torch.argmin)
    t = ext(1.0, 2.2, torch.argmax)
    assert p[1] > 0 and t[1] > 0 and q[1] < 0 and s[1] < 0
    assert p[0] < q[0] < 0 < s[0] < t[0]
    assert abs(p[0] - (-math.pi / 3)) < 0.05 and abs(t[0] - math.pi / 2) < 0.05
    # R dominates T and P, as in a normal ECG
    assert beat[k_r] > 2 * t[1] > 0 and beat[k_r] > 2 * p[1]


# ----------------------------------------------------------------- batching / shapes
def test_batch_matches_individual(z_ref, phase):
    g = torch.Generator().manual_seed(0)
    zs = z_ref.repeat(6, 1)
    zs[:, 5:15] *= 1 + 0.2 * (2 * torch.rand(6, 10, generator=g, dtype=torch.float64) - 1)
    omegas = torch.tensor([5.0, 6.0, 6.28, 7.0, 8.0, 9.0], dtype=torch.float64)
    z0s = torch.linspace(-0.1, 0.1, 6, dtype=torch.float64)
    out = generate_beat(zs, phase, omegas, z0s)
    assert out.shape == (6, N)
    for k in range(6):
        assert torch.allclose(out[k], generate_beat(zs[k], phase, omegas[k].item(), z0s[k].item()))
    # scalar omega broadcast
    assert generate_beat(zs, phase, OMEGA).shape == (6, N)


def test_input_validation(z_ref, phase):
    with pytest.raises(ValueError, match="omega"):
        generate_beat(z_ref, phase, 0.0)
    with pytest.raises(ValueError, match="omega"):
        generate_beat(z_ref.repeat(2, 1), phase, torch.ones(3, dtype=torch.float64))
    with pytest.raises(ValueError, match="phase"):
        generate_beat(z_ref, phase.float(), OMEGA)
    with pytest.raises(ValueError, match="phase"):
        generate_beat(z_ref, phase.view(2, -1), OMEGA)
    with pytest.raises(ValueError, match="z0"):
        generate_beat(z_ref, phase, OMEGA, torch.zeros(2, dtype=torch.float64))
    bad = z_ref.clone()
    bad[12] = -0.1
    with pytest.raises(ValueError, match="positive"):
        generate_beat(bad, phase, OMEGA)


# ----------------------------------------------------------------- differentiability
def test_gradcheck_wrt_parameters(z_ref):
    p = phase_grid(64, dtype=torch.float64)
    z = z_ref.clone().unsqueeze(0).repeat(2, 1).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda zz: generate_beat(zz, p, OMEGA), (z,), eps=1e-6, atol=1e-6)


def test_gradcheck_wrt_omega_and_z0(z_ref):
    p = phase_grid(32, dtype=torch.float64)
    omega = torch.tensor([OMEGA, 5.0], dtype=torch.float64, requires_grad=True)
    z0 = torch.tensor([0.0, 0.2], dtype=torch.float64, requires_grad=True)
    zs = z_ref.repeat(2, 1)
    assert torch.autograd.gradcheck(lambda w, c: generate_beat(zs, p, w, c), (omega, z0))


def test_every_parameter_influences_the_waveform(z_ref, phase):
    """Each column of the Jacobian d beat / d z is finite and non-zero.

    (A scalar-loss gradient is not a good check here: for a symmetric loss some
    components can cancel exactly, which says nothing about differentiability.)
    """
    jac = torch.autograd.functional.jacobian(lambda zz: generate_beat(zz, phase, OMEGA), z_ref)
    assert jac.shape == (N, 15)
    assert torch.isfinite(jac).all()
    col_norms = jac.norm(dim=0)
    assert (col_norms > 1e-6).all(), col_norms


def test_float32_matches_float64(z_ref):
    p64 = phase_grid(N, dtype=torch.float64)
    out64 = generate_beat(z_ref, p64, OMEGA)
    out32 = generate_beat(z_ref.float(), p64.float(), OMEGA)
    assert torch.allclose(out32.double(), out64, atol=1e-6)


# ----------------------------------------------------------------- module wrapper
def test_generator_module_has_no_trainable_parameters(z_ref):
    gen = DynamicalECGGenerator(N, dtype=torch.float64)
    assert len(list(gen.parameters())) == 0
    assert "phase" in dict(gen.named_buffers())
    out = gen(z_ref.repeat(3, 1), OMEGA)
    assert out.shape == (3, N)
    assert torch.allclose(out[0], generate_beat(z_ref, phase_grid(N, dtype=torch.float64), OMEGA))
