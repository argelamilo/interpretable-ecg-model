"""Tests for parameter definitions, reference values and constraint validation."""

import math

import pytest
import torch

from ecg_representation.generator import (
    N_PARAMS,
    PARAMETER_NAMES,
    WAVES,
    check_reference_signs,
    load_reference_parameters,
    pack_parameters,
    parameter_index,
    unpack_parameters,
    validate_parameters,
)

# Table I of McSharry et al. (2003), transcribed independently of the YAML config
# so that a typo in either place is caught.
TABLE_I = {
    "theta": [-math.pi / 3, -math.pi / 12, 0.0, math.pi / 12, math.pi / 2],
    "a": [1.2, -5.0, 30.0, -7.5, 0.75],
    "b": [0.25, 0.1, 0.1, 0.1, 0.4],
    "time_s": [-0.2, -0.05, 0.0, 0.05, 0.3],
}


@pytest.fixture(scope="module")
def ref():
    return load_reference_parameters()


def test_reference_matches_table_I(ref):
    for key, expected in TABLE_I.items():
        assert getattr(ref, key) == pytest.approx(expected, abs=1e-12), key
    assert "Table I" in ref.source


def test_vector_layout():
    assert N_PARAMS == 15
    assert WAVES == ("P", "Q", "R", "S", "T")
    assert PARAMETER_NAMES[:5] == ("theta_P", "theta_Q", "theta_R", "theta_S", "theta_T")
    assert PARAMETER_NAMES[5] == "a_P" and PARAMETER_NAMES[14] == "b_T"
    assert parameter_index("a_R") == 7
    with pytest.raises(KeyError):
        parameter_index("c_R")


def test_reference_vector_order(ref):
    z = ref.as_vector(torch.float64)
    assert z.shape == (15,)
    theta, a, b = unpack_parameters(z)
    assert theta.tolist() == pytest.approx(TABLE_I["theta"])
    assert a.tolist() == pytest.approx(TABLE_I["a"])
    assert b.tolist() == pytest.approx(TABLE_I["b"])


def test_pack_unpack_roundtrip():
    z = torch.randn(4, 15)
    assert torch.equal(pack_parameters(*unpack_parameters(z)), z)
    with pytest.raises(ValueError):
        pack_parameters(torch.zeros(4), torch.zeros(5), torch.zeros(5))
    with pytest.raises(ValueError):
        unpack_parameters(torch.zeros(14))


def test_reference_is_admissible_and_signs(ref):
    z = ref.as_vector()
    validate_parameters(z)
    validate_parameters(z.repeat(3, 1))
    check_reference_signs(z, ref)
    assert ref.signs == (1, -1, 1, -1, 1)


@pytest.mark.parametrize(
    "mutate, msg",
    [
        (lambda z: z.__setitem__(12, 0.0), "strictly positive"),        # b_R = 0
        (lambda z: z.__setitem__(10, -0.25), "strictly positive"),      # b_P < 0
        (lambda z: z.__setitem__(1, 0.1), "ordered"),                   # theta_Q > theta_R
        (lambda z: z.__setitem__(3, 0.0), "ordered"),                   # theta_S == theta_R
        (lambda z: z.__setitem__(4, math.pi), r"\[-pi, pi\)"),         # theta_T = pi (excluded)
        (lambda z: z.__setitem__(0, -4.0), r"\[-pi, pi\)"),
        (lambda z: z.__setitem__(7, float("nan")), "NaN"),
        (lambda z: z.__setitem__(8, float("inf")), "NaN"),
    ],
)
def test_validation_rejects_inadmissible(ref, mutate, msg):
    z = ref.as_vector(torch.float64).clone()
    mutate(z)
    with pytest.raises(ValueError, match=msg):
        validate_parameters(z)
    # also inside a batch: one bad row is enough
    batch = ref.as_vector(torch.float64).repeat(3, 1)
    batch[1] = z
    with pytest.raises(ValueError, match=msg):
        validate_parameters(batch)


def test_validation_shape_and_type_errors():
    with pytest.raises(TypeError):
        validate_parameters([0.0] * 15)
    with pytest.raises(TypeError):
        validate_parameters(torch.zeros(15, dtype=torch.int64))
    with pytest.raises(ValueError):
        validate_parameters(torch.zeros(14))
    with pytest.raises(ValueError):
        validate_parameters(torch.zeros(2, 3, 15))


def test_ordering_check_can_be_disabled(ref):
    z = ref.as_vector(torch.float64).clone()
    z[1] = 0.1  # Q after R
    validate_parameters(z, check_ordering=False)


def test_sign_check(ref):
    z = ref.as_vector(torch.float64).clone()
    z[6] = 5.0  # a_Q flipped to positive
    with pytest.raises(ValueError, match="reference signs"):
        check_reference_signs(z, ref)
