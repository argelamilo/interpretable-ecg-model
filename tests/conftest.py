import pytest

from ecg_representation.parameters import load_reference_parameters


@pytest.fixture(scope="session")
def reference():
    return load_reference_parameters()
