"""Sampling box and joint parameter sampling."""

import math

import pytest
import torch

from ecg_representation.parameters import check_reference_signs, parameter_index, validate_parameters
from ecg_representation.sampling import (
    SamplingBox,
    box_from_config,
    make_box,
    sample_joint,
    sample_rr,
)


def test_box_ranges(default_box):
    box = default_box
    j = parameter_index("a_Q")
    assert box.low[j].item() == pytest.approx(-6.0) and box.high[j].item() == pytest.approx(-4.0)
    j = parameter_index("b_T")
    assert box.low[j].item() == pytest.approx(0.32) and box.high[j].item() == pytest.approx(0.48)
    j = parameter_index("theta_P")
    assert box.low[j].item() == pytest.approx(-math.pi / 3 - 0.1) and box.high[j].item() == pytest.approx(-math.pi / 3 + 0.1)
    j = parameter_index("theta_R")
    assert box.low[j].item() == pytest.approx(-0.1) and box.high[j].item() == pytest.approx(0.1)
    assert torch.allclose((box.low + box.high) / 2, box.reference)


def test_samples_are_inside_the_box_and_admissible(default_box, reference):
    z = sample_joint(default_box, 2000, torch.Generator().manual_seed(1))
    assert z.shape == (2000, 15)
    assert ((z >= default_box.low) & (z <= default_box.high)).all()
    validate_parameters(z)  # positive widths, wave order
    check_reference_signs(z, reference)
    coverage = (z.max(dim=0).values - z.min(dim=0).values) / (default_box.high - default_box.low)
    assert (coverage > 0.95).all()  # all 15 parameters vary over their range


def test_sampling_is_reproducible(default_box):
    a = sample_joint(default_box, 10, torch.Generator().manual_seed(5))
    b = sample_joint(default_box, 10, torch.Generator().manual_seed(5))
    assert torch.equal(a, b)


def test_inadmissible_boxes_are_rejected(reference):
    with pytest.raises(ValueError, match="overlap"):
        make_box(reference, theta_abs=0.2, a_rel=0.2, b_rel=0.2)  # Q and R intervals overlap
    with pytest.raises(ValueError, match="a_rel"):
        make_box(reference, theta_abs=0.1, a_rel=1.0, b_rel=0.2)
    with pytest.raises(ValueError, match="b_rel"):
        make_box(reference, theta_abs=0.1, a_rel=0.2, b_rel=1.2)


def test_box_from_config_and_roundtrip(reference, default_box):
    box = box_from_config({"theta_abs": 0.1, "a_rel": 0.2, "b_rel": 0.2}, reference)
    assert torch.equal(box.low, default_box.low) and torch.equal(box.high, default_box.high)
    restored = SamplingBox.from_dict(box.to_dict())
    assert torch.equal(restored.low, box.low) and torch.equal(restored.high, box.high)


def test_rr_is_uniform_over_the_range():
    rr = sample_rr(0.6, 1.3, 20000, torch.Generator().manual_seed(0))
    assert ((rr >= 0.6) & (rr <= 1.3)).all()
    assert abs(float(rr.mean()) - 0.95) < 0.01
    assert float(rr.min()) < 0.61 and float(rr.max()) > 1.29


def test_invalid_rr_ranges_are_rejected():
    for low, high in ((1.0, 0.9), (0.0, 0.5), (0.6, 0.6)):
        with pytest.raises(ValueError, match="RR"):
            sample_rr(low, high, 10)
