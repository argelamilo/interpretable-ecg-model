import pytest

from ecg_representation.parameters import load_reference_parameters
from ecg_representation.sampling import make_box


@pytest.fixture(scope="session")
def reference():
    return load_reference_parameters()


@pytest.fixture(scope="session")
def default_box(reference):
    return make_box(reference, theta_abs=0.10, a_rel=0.20, b_rel=0.20)
