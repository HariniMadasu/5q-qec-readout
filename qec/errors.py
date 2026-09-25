"""
5-Qubit Quantum Error Correction Code ([[5,1,3]]) - Error Injection and Noise Models.

Supports:
- 15 deterministic single-qubit Pauli errors (X_i, Y_i, Z_i for i in 0..4).
- Identity (no error).
- Multi-qubit Pauli error strings.
- Stochastic single-qubit and multi-qubit depolarizing, bit-flip, and phase-flip error channels.
- Applying errors to statevectors and Qiskit QuantumCircuits.
"""

import numpy as np
from typing import List, Tuple, Optional
from qec.stabilizers import PAULI_DICT, pauli_string_to_matrix

# Canonical list of all 15 single-qubit errors plus No-Error
ALL_SINGLE_QUBIT_ERRORS: List[Tuple[str, int]] = []
ALL_SINGLE_QUBIT_ERRORS.append(("I", 0))
for _q in range(5):
    for _p in ["X", "Y", "Z"]:
        ALL_SINGLE_QUBIT_ERRORS.append((_p, _q))


def get_error_string(pauli_type: str, qubit_idx: int, num_qubits: int = 5) -> str:
    """Construct an n-qubit Pauli string with an error on a specific qubit."""
    if pauli_type == "I" or qubit_idx < 0:
        return "I" * num_qubits
    chars = ["I"] * num_qubits
    chars[qubit_idx] = pauli_type
    return "".join(chars)


def apply_error_to_statevector(statevector: np.ndarray, pauli_type: str, qubit_idx: int) -> np.ndarray:
    """
    Apply a single-qubit Pauli error (X, Y, Z, or I) to a 32-element statevector.
    """
    err_str = get_error_string(pauli_type, qubit_idx, 5)
    err_mat = pauli_string_to_matrix(err_str)
    corrupted_sv = err_mat @ statevector
    return corrupted_sv / np.linalg.norm(corrupted_sv)


def apply_pauli_string_to_statevector(statevector: np.ndarray, pauli_str: str) -> np.ndarray:
    """Apply an arbitrary 5-qubit Pauli string to a statevector."""
    err_mat = pauli_string_to_matrix(pauli_str)
    corrupted_sv = err_mat @ statevector
    return corrupted_sv / np.linalg.norm(corrupted_sv)


def apply_error_to_circuit(qc, pauli_type: str, qubit_idx: int):
    """
    Append single-qubit Pauli error to a Qiskit QuantumCircuit.
    """
    if pauli_type == "X":
        qc.x(qubit_idx)
    elif pauli_type == "Y":
        qc.y(qubit_idx)
    elif pauli_type == "Z":
        qc.z(qubit_idx)
    elif pauli_type == "I":
        pass
    else:
        raise ValueError(f"Unknown Pauli error type: {pauli_type}")


def sample_physical_depolarizing_error(p_error: float, num_qubits: int = 5, rng: Optional[np.random.Generator] = None) -> List[Tuple[str, int]]:
    """
    Sample independent single-qubit depolarizing noise on each qubit with probability p_error.
    For each qubit with probability p_error, an error X, Y, or Z is chosen with probability p_error / 3.
    """
    if rng is None:
        rng = np.random.default_rng()
    
    errors = []
    for q in range(num_qubits):
        r = rng.random()
        if r < p_error:
            # Choose uniformly among X, Y, Z
            sub_r = rng.integers(0, 3)
            p_type = ["X", "Y", "Z"][sub_r]
            errors.append((p_type, q))
    return errors
