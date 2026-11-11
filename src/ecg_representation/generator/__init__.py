"""Fixed, differentiable phase-domain McSharry ECG generator and its parameters."""

from ecg_representation.generator.dynamical_ecg import (
    DynamicalECGGenerator,
    component_waveforms,
    generate_beat,
    peak_amplitude,
    phase_grid,
    phase_to_time,
    wrap_phase,
)
from ecg_representation.generator.parameters import (
    N_PARAMS,
    N_WAVES,
    PARAMETER_NAMES,
    PARAMETER_UNITS,
    WAVES,
    ReferenceParameters,
    check_reference_signs,
    load_reference_parameters,
    pack_parameters,
    parameter_index,
    unpack_parameters,
    validate_parameters,
)

__all__ = [
    "DynamicalECGGenerator",
    "N_PARAMS",
    "N_WAVES",
    "PARAMETER_NAMES",
    "PARAMETER_UNITS",
    "ReferenceParameters",
    "WAVES",
    "check_reference_signs",
    "component_waveforms",
    "generate_beat",
    "load_reference_parameters",
    "pack_parameters",
    "parameter_index",
    "peak_amplitude",
    "phase_grid",
    "phase_to_time",
    "unpack_parameters",
    "validate_parameters",
    "wrap_phase",
]
