import numpy as np
import pytest
import torch

from ecg_representation.fitting import fit_recording, model_leads
from ecg_representation.generator import GeneratorSettings, reference_mv_per_unit
from ecg_representation.leads import INDEPENDENT, LEADS, dependent_lead_residuals
from ecg_representation.ptbxl import FIT_MARGIN_S, fit_window

FS = 250.0
GAINS = torch.tensor([1.0, 0.6, -0.8, -1.0, 0.5, 1.2, 0.9, 0.7], dtype=torch.float64)


@pytest.fixture(scope="module")
def params(reference):
    return reference.as_vector(torch.float64)


@pytest.fixture(scope="module")
def settings(params):
    return GeneratorSettings(fs=FS, mv_per_unit=reference_mv_per_unit(params))


@pytest.fixture(scope="module")
def peaks():
    rr = np.array([0.82, 0.86, 0.8, 0.9, 0.84, 0.88, 0.81, 0.87, 0.85, 0.83, 0.89])
    return np.round((0.4 + np.concatenate([[0.0], np.cumsum(rr)])) * FS).astype(int)


def _leads(params: torch.Tensor):
    theta = params[:5].clone()
    a = GAINS[:, None] * params[5:10]
    b = params[10:].expand(len(INDEPENDENT), -1).clone()
    z_start = torch.linspace(-0.1, 0.1, len(INDEPENDENT), dtype=torch.float64)
    return theta, a, b, z_start


def test_derived_leads_follow_the_limb_lead_formulas(params, settings, peaks):
    leads = model_leads(*_leads(params), peaks, 2500, settings).numpy()
    for residual in dependent_lead_residuals(leads).values():
        assert np.abs(residual).max() < 1e-12


@pytest.mark.parametrize(
    ("lead", "affected"),
    [("V3", {"V3"}), ("I", {"I", "III", "aVR", "aVL", "aVF"}), ("II", {"II", "III", "aVR", "aVL", "aVF"})],
)
def test_a_lead_amplitude_changes_only_that_lead_and_the_leads_derived_from_it(params, settings, peaks, lead, affected):
    theta, a, b, z_start = _leads(params)
    before = model_leads(theta, a, b, z_start, peaks, 2500, settings)
    changed = a.clone()
    changed[INDEPENDENT.index(lead), 2] *= 1.5
    after = model_leads(theta, changed, b, z_start, peaks, 2500, settings)
    differs = (after - before).abs().amax(dim=-1) > 1e-9
    assert {name for name, d in zip(LEADS, differs.tolist()) if d} == affected


def test_gradients_reach_every_parameter(params, settings, peaks):
    variables = [v.clone().requires_grad_(True) for v in _leads(params)]
    model_leads(*variables, peaks, 2500, settings).pow(2).sum().backward()
    for v in variables:
        assert torch.isfinite(v.grad).all()
        assert v.grad.abs().max() > 0


def test_fitting_recovers_a_recording_made_by_the_model(params, settings, peaks):
    theta, a, b, z_start = _leads(params)
    shifts = torch.tensor([0.05, -0.03, 0.02, 0.03, -0.05], dtype=torch.float64)
    target = model_leads(theta + shifts, a, 1.1 * b, z_start, peaks, 2500, settings)
    fit = fit_recording(target, peaks, settings, params, iterations=4000)
    start, stop = fit_window(peaks, 2500, FS, FIT_MARGIN_S)
    assert fit.window == (start, stop)
    error = (fit.leads - target)[..., start:stop].pow(2).mean().sqrt()
    assert float(error) < 1e-3
