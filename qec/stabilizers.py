"""
5-Qubit Quantum Error Correction Code ([[5,1,3]]) - Stabilizers and Operators.

Stabilizer Generators:
    S1 = X Z Z X I
    S2 = I X Z Z X
    S3 = X I X Z Z
    S4 = Z X I X Z

Logical Pauli Operators:
    X_L = X X X X X
    Z_L = Z Z Z Z Z
    Y_L = -Y Y Y Y Y
"""

import numpy as np

# Pauli matrices
I_MAT = np.array([[1, 0], [0, 1]], dtype=complex)
X_MAT = np.array([[0, 1], [1, 0]], dtype=complex)
Y_MAT = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z_MAT = np.array([[1, 0], [0, -1]], dtype=complex)

PAULI_DICT = {
    'I': I_MAT,
    'X': X_MAT,
    'Y': Y_MAT,
    'Z': Z_MAT,
}

# Stabilizer generator strings (qubit order: q0, q1, q2, q3, q4)
STABILIZERS = [
    "XZZXI",  # S1
    "IXZZX",  # S2
    "XIXZZ",  # S3
    "ZXIXZ",  # S4
]

# Logical operator strings
LOGICAL_X = "XXXXX"
LOGICAL_Z = "ZZZZZ"
LOGICAL_Y = "YYYYY"


def pauli_string_to_matrix(pauli_str: str) -> np.ndarray:
    """Compute the 2^n x 2^n matrix for an n-qubit Pauli string."""
    mat = np.array([[1.0]], dtype=complex)
    for p in pauli_str:
        mat = np.kron(mat, PAULI_DICT[p])
    return mat


def get_stabilizer_matrices():
    """Return the 32x32 matrices for the 4 stabilizer generators."""
    return [pauli_string_to_matrix(s) for s in STABILIZERS]


def get_logical_matrices():
    """Return logical X, Y, Z matrices."""
    x_l = pauli_string_to_matrix(LOGICAL_X)
    z_l = pauli_string_to_matrix(LOGICAL_Z)
    y_l = 1j * (x_l @ z_l)  # Y_L = -Y^5 = i X_L Z_L
    return x_l, y_l, z_l


def pauli_commute(p1: str, p2: str) -> int:
    """
    Returns 0 if single-quali Pauli operators commute, 1 if they anticommute.
    """
    if p1 == 'I' or p2 == 'I' or p1 == p2:
        return 0
    return 1


def pauli_string_commutation(pauli_str1: str, pauli_str2: str) -> int:
    """
    Returns 0 if two n-qubit Pauli strings commute, 1 if they anticommute.
    """
    anticomm_count = sum(pauli_commute(a, b) for a, b in zip(pauli_str1, pauli_str2))
    return anticomm_count % 2


def calculate_theoretical_syndrome(error_str: str) -> tuple:
    """
    Calculate the 4-bit syndrome (s1, s2, s3, s4) for a given error string.
    s_k = 0 if Error commutes with S_k (+1 eigenvalue).
    s_k = 1 if Error anticommutes with S_k (-1 eigenvalue).
    """
    return tuple(pauli_string_commutation(error_str, stab) for stab in STABILIZERS)


def generate_theoretical_lut() -> dict:
    """
    Generate the complete 16-element Lookup Table (LUT) mapping 4-bit syndromes to single-qubit Pauli errors.
    """
    lut = {}
    # No error
    lut[(0, 0, 0, 0)] = ("I", 0)

    # 15 single-qubit errors
    for q in range(5):
        for p in ['X', 'Y', 'Z']:
            err_chars = ['I'] * 5
            err_chars[q] = p
            err_str = "".join(err_chars)
            syn = calculate_theoretical_syndrome(err_str)
            lut[syn] = (p, q)

    return lut


def get_code_projector() -> np.ndarray:
    """
    Construct the 32x32 projector onto the [[5,1,3]] code subspace:
    P = 1/16 * prod_{k=1}^4 (I_32 + S_k)
    """
    i32 = np.eye(32, dtype=complex)
    proj = i32.copy()
    for s_mat in get_stabilizer_matrices():
        proj = proj @ (i32 + s_mat) / 2.0
    return proj
