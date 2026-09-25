"""
Quantum Error Correction ([[5,1,3]] Code) Package.
"""

from qec.stabilizers import (
    STABILIZERS,
    LOGICAL_X,
    LOGICAL_Z,
    LOGICAL_Y,
    get_stabilizer_matrices,
    get_logical_matrices,
    calculate_theoretical_syndrome,
    generate_theoretical_lut,
    get_code_projector,
)
from qec.encoder import (
    get_logical_zero_statevector,
    get_logical_one_statevector,
    get_arbitrary_logical_statevector,
    get_plus_logical_statevector,
    get_minus_logical_statevector,
    build_5qubit_encoder_circuit,
    build_canonical_statevector_circuit,
)
from qec.errors import (
    ALL_SINGLE_QUBIT_ERRORS,
    get_error_string,
    apply_error_to_statevector,
    apply_pauli_string_to_statevector,
    apply_error_to_circuit,
    sample_physical_depolarizing_error,
)
from qec.syndrome import (
    extract_syndrome_projective,
    measure_syndrome_with_ancillas_9q,
    measure_syndrome_with_collapse,
    build_syndrome_measurement_circuit,
)
from qec.decoder import (
    LookupTableDecoder,
    SoftMAPDecoder,
    compute_state_fidelity,
    is_logical_state_valid,
)

__all__ = [
    "STABILIZERS",
    "LOGICAL_X",
    "LOGICAL_Z",
    "LOGICAL_Y",
    "get_stabilizer_matrices",
    "get_logical_matrices",
    "calculate_theoretical_syndrome",
    "generate_theoretical_lut",
    "get_code_projector",
    "get_logical_zero_statevector",
    "get_logical_one_statevector",
    "get_arbitrary_logical_statevector",
    "get_plus_logical_statevector",
    "get_minus_logical_statevector",
    "build_5qubit_encoder_circuit",
    "build_canonical_statevector_circuit",
    "ALL_SINGLE_QUBIT_ERRORS",
    "get_error_string",
    "apply_error_to_statevector",
    "apply_pauli_string_to_statevector",
    "apply_error_to_circuit",
    "sample_physical_depolarizing_error",
    "extract_syndrome_projective",
    "measure_syndrome_with_ancillas_9q",
    "measure_syndrome_with_collapse",
    "build_syndrome_measurement_circuit",
    "LookupTableDecoder",
    "SoftMAPDecoder",
    "compute_state_fidelity",
    "is_logical_state_valid",
]
