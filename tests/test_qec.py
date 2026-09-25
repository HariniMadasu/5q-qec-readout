"""
Unit Tests for Quantum Error Correction ([[5,1,3]] Code) Module.
"""

import pytest
import numpy as np
from qec.stabilizers import (
    STABILIZERS,
    LOGICAL_X,
    LOGICAL_Z,
    get_stabilizer_matrices,
    get_logical_matrices,
    pauli_string_commutation,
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
)
from qec.errors import (
    ALL_SINGLE_QUBIT_ERRORS,
    apply_error_to_statevector,
    get_error_string,
)
from qec.syndrome import (
    extract_syndrome_projective,
    measure_syndrome_with_ancillas_9q,
    measure_syndrome_with_collapse,
)
from qec.decoder import (
    LookupTableDecoder,
    SoftMAPDecoder,
    compute_state_fidelity,
)


def test_stabilizers_commutation():
    """All 4 stabilizer generators must pairwise commute."""
    s_mats = get_stabilizer_matrices()
    for i in range(4):
        for j in range(i + 1, 4):
            comm = s_mats[i] @ s_mats[j] - s_mats[j] @ s_mats[i]
            assert np.max(np.abs(comm)) < 1e-10, f"Stabilizers S{i+1} and S{j+1} do not commute!"


def test_logical_operators_commutation():
    """Logical X and Z must commute with all stabilizers and anticommute with each other."""
    s_mats = get_stabilizer_matrices()
    x_l, y_l, z_l = get_logical_matrices()

    for k, s_mat in enumerate(s_mats):
        comm_x = x_l @ s_mat - s_mat @ x_l
        comm_z = z_l @ s_mat - s_mat @ z_l
        assert np.max(np.abs(comm_x)) < 1e-10, f"X_L does not commute with S{k+1}!"
        assert np.max(np.abs(comm_z)) < 1e-10, f"Z_L does not commute with S{k+1}!"

    anticomm = x_l @ z_l + z_l @ x_l
    assert np.max(np.abs(anticomm)) < 1e-10, "X_L and Z_L do not anticommute!"


def test_logical_codewords_stabilizers():
    """|0_L> and |1_L> must be +1 eigenstates of all 4 stabilizers."""
    psi0_l = get_logical_zero_statevector()
    psi1_l = get_logical_one_statevector()
    s_mats = get_stabilizer_matrices()

    for k, s_mat in enumerate(s_mats):
        res0 = s_mat @ psi0_l
        assert np.allclose(res0, psi0_l, atol=1e-7), f"|0_L> is not +1 eigenstate of S{k+1}!"
        res1 = s_mat @ psi1_l
        assert np.allclose(res1, psi1_l, atol=1e-7), f"|1_L> is not +1 eigenstate of S{k+1}!"


def test_unique_syndromes_for_all_15_errors():
    """All 15 single-qubit Pauli errors must yield distinct non-zero syndromes."""
    syndromes = set()
    for p_type, q_idx in ALL_SINGLE_QUBIT_ERRORS:
        err_str = get_error_string(p_type, q_idx, 5)
        syn = calculate_theoretical_syndrome(err_str)
        if p_type == "I":
            assert syn == (0, 0, 0, 0), "No-error syndrome must be (0,0,0,0)"
        else:
            assert syn != (0, 0, 0, 0), f"Error {p_type} on Q{q_idx} yielded zero syndrome!"
            assert syn not in syndromes, f"Duplicate syndrome {syn} for error {p_type} on Q{q_idx}!"
            syndromes.add(syn)

    assert len(syndromes) == 15, f"Expected 15 unique syndromes, found {len(syndromes)}"


def test_9qubit_ancilla_circuit_matches_all_15_errors():
    """9-qubit unitary stabilizer circuit must match analytical syndromes exactly for all 16 cases."""
    psi0_l = get_logical_zero_statevector()
    for p_type, q_idx in ALL_SINGLE_QUBIT_ERRORS:
        err_str = get_error_string(p_type, q_idx, 5)
        expected_syn = calculate_theoretical_syndrome(err_str)
        corrupted_sv = apply_error_to_statevector(psi0_l, p_type, q_idx)

        circ_syn, collapsed_sv, _ = measure_syndrome_with_ancillas_9q(corrupted_sv)
        assert circ_syn == expected_syn, (
            f"Ancilla circuit syndrome {circ_syn} does not match expected {expected_syn} for error {p_type} on Q{q_idx}!"
        )


def test_soft_map_decoder_noiseless():
    """Soft MAP decoder must perfectly correct all 15 single-qubit errors in noiseless limit."""
    psi0_l = get_logical_zero_statevector()
    soft_decoder = SoftMAPDecoder()

    # Ideal noiseless IQ centroids for 4 ancillas
    mu_0 = [np.array([1.0, 0.0]) for _ in range(4)]
    mu_1 = [np.array([-1.0, 0.0]) for _ in range(4)]
    soft_decoder.set_calibration(mu_0, mu_1, [0.01 ** 2] * 4)

    for p_type, q_idx in ALL_SINGLE_QUBIT_ERRORS:
        err_str = get_error_string(p_type, q_idx, 5)
        expected_syn = calculate_theoretical_syndrome(err_str)
        
        # Construct noiseless IQ points
        iq_points = [(1.0, 0.0) if bit == 0 else (-1.0, 0.0) for bit in expected_syn]
        pred_err, pred_syn, _ = soft_decoder.decode_soft(iq_points)

        assert pred_err == (p_type, q_idx), f"Soft MAP misidentified error {(p_type, q_idx)} as {pred_err}!"
        assert pred_syn == expected_syn
