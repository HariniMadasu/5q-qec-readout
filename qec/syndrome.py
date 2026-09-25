"""
5-Qubit Quantum Error Correction Code ([[5,1,3]]) - Syndrome Extraction.

Provides:
- Exact 9-qubit ancilla-assisted stabilizer extraction circuit simulation (5 data qubits + 4 syndrome ancillas).
- Fast 5-qubit projective stabilizer expectation value evaluation.
- Sequential stabilizer measurement with projection and state collapse.
- Qiskit QuantumCircuit builder for export and visualization.
"""

import numpy as np
from typing import Tuple, List, Optional
from qec.stabilizers import (
    STABILIZERS,
    PAULI_DICT,
    X_MAT,
    Y_MAT,
    Z_MAT,
    I_MAT,
    get_stabilizer_matrices,
    calculate_theoretical_syndrome,
)


def _apply_1q_gate(state: np.ndarray, gate: np.ndarray, target: int, num_qubits: int) -> np.ndarray:
    """Apply a 2x2 unitary gate to target qubit in an n-qubit statevector."""
    tensor = state.reshape([2] * num_qubits)
    # Contract gate matrix with target axis
    tensor = np.tensordot(gate, tensor, axes=(1, target))
    # Move target axis from 0 back to target position
    tensor = np.moveaxis(tensor, 0, target)
    return tensor.reshape(-1)


def _apply_controlled_gate(
    state: np.ndarray,
    gate: np.ndarray,
    control: int,
    target: int,
    num_qubits: int
) -> np.ndarray:
    """Apply a controlled-unitary gate with control and target qubits."""
    tensor = state.reshape([2] * num_qubits)
    # Slices for control == 0 (identity) and control == 1 (apply gate)
    idx_1 = [slice(None)] * num_qubits
    idx_1[control] = 1
    sub_tensor = tensor[tuple(idx_1)]
    
    # Target index in sub_tensor (shifted if target > control)
    sub_target = target if target < control else target - 1
    sub_tensor = np.tensordot(gate, sub_tensor, axes=(1, sub_target))
    sub_tensor = np.moveaxis(sub_tensor, 0, sub_target)
    
    tensor[tuple(idx_1)] = sub_tensor
    return tensor.reshape(-1)


H_MAT = (1.0 / np.sqrt(2.0)) * np.array([[1, 1], [1, -1]], dtype=complex)


def extract_syndrome_projective(statevector: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Compute the ideal 4-bit syndrome (s1, s2, s3, s4) by evaluating
    the expectation values <psi| S_k |psi> for k=1,2,3,4 on a 5-qubit statevector.
    
    Returns:
        tuple of ints (s1, s2, s3, s4) where s_k in {0, 1}.
        s_k = 0 corresponds to +1 eigenvalue.
        s_k = 1 corresponds to -1 eigenvalue.
    """
    s_mats = get_stabilizer_matrices()
    syndrome = []
    
    for s_mat in s_mats:
        exp_val = np.vdot(statevector, s_mat @ statevector).real
        if exp_val > 0.5:
            syndrome.append(0)
        elif exp_val < -0.5:
            syndrome.append(1)
        else:
            p_plus = (1.0 + exp_val) / 2.0
            syndrome.append(0 if p_plus >= 0.5 else 1)
            
    return tuple(syndrome)


def measure_syndrome_with_ancillas_9q(
    data_statevector: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[Tuple[int, int, int, int], np.ndarray, np.ndarray]:
    """
    Simulate the exact 9-qubit unitary stabilizer extraction circuit:
    - 5 Data Qubits: indices 0, 1, 2, 3, 4 (initialized in data_statevector)
    - 4 Ancilla Qubits: indices 5, 6, 7, 8 (measuring S1, S2, S3, S4, initialized in |0>)
    
    Circuit per stabilizer S_k:
    1. H on ancilla a_k
    2. Controlled-Pauli C(S_{k, j}) between ancilla a_k and data qubit d_j
    3. H on ancilla a_k
    
    Returns:
        (measured_syndrome, collapsed_data_statevector, full_9qubit_statevector)
    """
    if rng is None:
        rng = np.random.default_rng()
        
    num_qubits = 9
    # Initialize 9-qubit state |psi_data> (x) |0000>_ancilla
    ancilla_0 = np.zeros(16, dtype=complex)
    ancilla_0[0] = 1.0
    state_9q = np.kron(data_statevector, ancilla_0)
    
    # Ancilla indices: a0=5, a1=6, a2=7, a3=8
    ancilla_indices = [5, 6, 7, 8]
    
    for k, stab_str in enumerate(STABILIZERS):
        anc_idx = ancilla_indices[k]
        
        # 1. H on ancilla
        state_9q = _apply_1q_gate(state_9q, H_MAT, anc_idx, num_qubits)
        
        # 2. Controlled Pauli gates between ancilla and data qubits
        for data_idx, pauli_op in enumerate(stab_str):
            if pauli_op == 'X':
                state_9q = _apply_controlled_gate(state_9q, X_MAT, control=anc_idx, target=data_idx, num_qubits=num_qubits)
            elif pauli_op == 'Z':
                state_9q = _apply_controlled_gate(state_9q, Z_MAT, control=anc_idx, target=data_idx, num_qubits=num_qubits)
            elif pauli_op == 'Y':
                state_9q = _apply_controlled_gate(state_9q, Y_MAT, control=anc_idx, target=data_idx, num_qubits=num_qubits)
            elif pauli_op == 'I':
                pass
                
        # 3. H on ancilla
        state_9q = _apply_1q_gate(state_9q, H_MAT, anc_idx, num_qubits)
        
    # Extract ancilla measurement probabilities
    tensor_9q = state_9q.reshape([2] * num_qubits)
    # Sum out data qubit axes (0..4) to get joint 4-ancilla density
    prob_tensor = np.abs(tensor_9q) ** 2
    ancilla_probs = np.sum(prob_tensor, axis=(0, 1, 2, 3, 4)).reshape(-1)
    
    # Sample 4-bit ancilla outcome according to Born rule
    ancilla_state_idx = rng.choice(16, p=ancilla_probs / np.sum(ancilla_probs))
    syndrome = tuple((ancilla_state_idx >> (3 - b)) & 1 for b in range(4))
    
    # Project 9-qubit state onto the sampled ancilla state to get collapsed data state
    anc_bits = [(ancilla_state_idx >> (3 - b)) & 1 for b in range(4)]
    idx_proj = [slice(None)] * 5 + anc_bits
    collapsed_data = tensor_9q[tuple(idx_proj)].reshape(-1)
    norm = np.linalg.norm(collapsed_data)
    if norm > 1e-12:
        collapsed_data = collapsed_data / norm
        
    return syndrome, collapsed_data, state_9q


def measure_syndrome_with_collapse(
    statevector: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[Tuple[int, int, int, int], np.ndarray]:
    """
    Perform sequential measurement of the 4 stabilizers, collapsing the statevector.
    
    Returns:
        (syndrome_tuple, collapsed_statevector)
    """
    if rng is None:
        rng = np.random.default_rng()
        
    s_mats = get_stabilizer_matrices()
    current_sv = statevector.copy()
    syndrome = []
    i32 = np.eye(32, dtype=complex)
    
    for s_mat in s_mats:
        exp_val = np.vdot(current_sv, s_mat @ current_sv).real
        p_plus = np.clip((1.0 + exp_val) / 2.0, 0.0, 1.0)
        
        outcome_bit = 0 if rng.random() < p_plus else 1
        syndrome.append(outcome_bit)
        
        sign = 1.0 if outcome_bit == 0 else -1.0
        proj = (i32 + sign * s_mat) / 2.0
        current_sv = proj @ current_sv
        norm = np.linalg.norm(current_sv)
        if norm > 1e-12:
            current_sv = current_sv / norm
            
    return tuple(syndrome), current_sv


def build_syndrome_measurement_circuit():
    """
    Build a Qiskit QuantumCircuit for syndrome extraction using 4 ancilla qubits.
    Data qubits: 0, 1, 2, 3, 4
    Ancilla qubits: 5, 6, 7, 8 (measuring S1, S2, S3, S4)
    Classical bits: 0, 1, 2, 3
    """
    try:
        from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    except ImportError:
        return None
        
    qr_data = QuantumRegister(5, name="data")
    qr_anc = QuantumRegister(4, name="ancilla")
    cr = ClassicalRegister(4, name="syn")
    qc = QuantumCircuit(qr_data, qr_anc, cr, name="Syndrome_Circuit")
    
    # Initialize ancillas in |+>
    for a in range(4):
        qc.h(qr_anc[a])
        
    # Stabilizer 1: X Z Z X I on data (0, 1, 2, 3, 4) -> Ancilla 0
    qc.cx(qr_anc[0], qr_data[0])
    qc.cz(qr_anc[0], qr_data[1])
    qc.cz(qr_anc[0], qr_data[2])
    qc.cx(qr_anc[0], qr_data[3])
    
    # Stabilizer 2: I X Z Z X on data (0, 1, 2, 3, 4) -> Ancilla 1
    qc.cx(qr_anc[1], qr_data[1])
    qc.cz(qr_anc[1], qr_data[2])
    qc.cz(qr_anc[1], qr_data[3])
    qc.cx(qr_anc[1], qr_data[4])
    
    # Stabilizer 3: X I X Z Z on data (0, 1, 2, 3, 4) -> Ancilla 2
    qc.cx(qr_anc[2], qr_data[0])
    qc.cx(qr_anc[2], qr_data[2])
    qc.cz(qr_anc[2], qr_data[3])
    qc.cz(qr_anc[2], qr_data[4])
    
    # Stabilizer 4: Z X I X Z on data (0, 1, 2, 3, 4) -> Ancilla 3
    qc.cz(qr_anc[3], qr_data[0])
    qc.cx(qr_anc[3], qr_data[1])
    qc.cx(qr_anc[3], qr_data[3])
    qc.cz(qr_anc[3], qr_data[4])
    
    # Measure ancillas in X-basis
    for a in range(4):
        qc.h(qr_anc[a])
        qc.measure(qr_anc[a], cr[a])
        
    return qc
