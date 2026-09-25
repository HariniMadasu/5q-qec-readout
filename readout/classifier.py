"""
IQ Readout State Classifier, Gaussian Likelihood Estimation, and Assignment Matrix Discrimination.

Features:
- Single-channel 2D IQ state discrimination (Optimal linear threshold, Fisher LDA, Gaussian Likelihood).
- Gaussian MAP likelihood parameters (centroids mu_0, mu_1, and noise variances sigma^2).
- Multi-channel state classification across 4 syndrome ancillas.
- 16x16 syndrome state assignment matrix generation.
- Multi-tier readout metrics:
  1. Per-ancilla assignment fidelity F_k
  2. Full-syndrome exact fidelity F_syn = P(s_hat = s)
  3. Syndrome Hamming distance distribution P(d_H(s_hat, s) = m)
"""

import numpy as np
from typing import List, Tuple, Dict, Optional, Any


class SingleQubitClassifier:
    """
    Discriminates between qubit states |0> and |1> in the complex IQ plane,
    and provides Gaussian conditional likelihoods.
    """

    def __init__(self, qubit_index: int):
        self.qubit_index = qubit_index
        self.mu_0 = np.array([0.0, 0.0])  # Centroid for state |0>
        self.mu_1 = np.array([0.0, 0.0])  # Centroid for state |1>
        self.var_0 = 1.0                  # Variance for state |0>
        self.var_1 = 1.0                  # Variance for state |1>
        self.projection_vector = np.array([1.0, 0.0])
        self.threshold = 0.0
        self.is_calibrated = False

    def calibrate(self, iq_samples_0: List[Tuple[float, float]], iq_samples_1: List[Tuple[float, float]]):
        """
        Calibrate discrimination boundary and Gaussian statistics using training samples.
        """
        arr_0 = np.array(iq_samples_0)  # Shape: (N, 2)
        arr_1 = np.array(iq_samples_1)  # Shape: (N, 2)

        self.mu_0 = np.mean(arr_0, axis=0)
        self.mu_1 = np.mean(arr_1, axis=0)

        # Estimate variances
        if len(arr_0) > 1:
            self.var_0 = float(np.mean(np.sum((arr_0 - self.mu_0) ** 2, axis=1)) / 2.0)
        else:
            self.var_0 = 0.05 ** 2

        if len(arr_1) > 1:
            self.var_1 = float(np.mean(np.sum((arr_1 - self.mu_1) ** 2, axis=1)) / 2.0)
        else:
            self.var_1 = 0.05 ** 2

        # Optimal projection vector: direction from mu_0 to mu_1
        diff = self.mu_1 - self.mu_0
        norm_diff = np.linalg.norm(diff)
        if norm_diff < 1e-9:
            self.projection_vector = np.array([1.0, 0.0])
        else:
            self.projection_vector = diff / norm_diff

        # Project centroids onto optimal axis
        proj_0 = np.dot(self.mu_0, self.projection_vector)
        proj_1 = np.dot(self.mu_1, self.projection_vector)
        self.threshold = (proj_0 + proj_1) / 2.0
        self.is_calibrated = True

    def classify(self, iq_point: Tuple[float, float]) -> int:
        """
        Classify a single (I, Q) measurement into binary state 0 or 1 via hard threshold.
        """
        point = np.array(iq_point)
        proj = np.dot(point, self.projection_vector)
        proj_0 = np.dot(self.mu_0, self.projection_vector)
        proj_1 = np.dot(self.mu_1, self.projection_vector)

        if proj_1 >= proj_0:
            return 1 if proj >= self.threshold else 0
        else:
            return 1 if proj < self.threshold else 0

    def compute_likelihoods(self, iq_point: Tuple[float, float]) -> Tuple[float, float]:
        """
        Compute Gaussian conditional likelihoods P(IQ | 0) and P(IQ | 1).
        
        Returns:
            (P(IQ | 0), P(IQ | 1))
        """
        pt = np.array(iq_point)
        var0 = max(self.var_0, 1e-8)
        var1 = max(self.var_1, 1e-8)

        d0_sq = np.sum((pt - self.mu_0) ** 2)
        d1_sq = np.sum((pt - self.mu_1) ** 2)

        p0 = (1.0 / (2.0 * np.pi * var0)) * np.exp(-d0_sq / (2.0 * var0))
        p1 = (1.0 / (2.0 * np.pi * var1)) * np.exp(-d1_sq / (2.0 * var1))
        return float(p0), float(p1)


class MultiQubitClassifier:
    """
    Manages state discrimination and assignment analysis across 4 syndrome ancilla channels.
    """

    def __init__(self, num_qubits: int = 4):
        self.num_qubits = num_qubits
        self.classifiers = [SingleQubitClassifier(i) for i in range(num_qubits)]

    def calibrate_from_phasors(self, phasors_0: List[complex], phasors_1: List[complex], noise_std: float = 0.05):
        """Calibrate directly using ideal analytical steady-state phasors."""
        for i in range(self.num_qubits):
            p0 = (phasors_0[i].real, phasors_0[i].imag)
            p1 = (phasors_1[i].real, phasors_1[i].imag)
            self.classifiers[i].calibrate([p0], [p1])
            self.classifiers[i].var_0 = noise_std ** 2
            self.classifiers[i].var_1 = noise_std ** 2

    def calibrate_from_data(
        self,
        calibration_data_0: List[List[Tuple[float, float]]],
        calibration_data_1: List[List[Tuple[float, float]]],
    ):
        """Calibrate all channels using simulated noisy calibration clusters."""
        for i in range(self.num_qubits):
            self.classifiers[i].calibrate(calibration_data_0[i], calibration_data_1[i])

    def classify_all(self, iq_points: List[Tuple[float, float]]) -> List[int]:
        """
        Classify multi-channel IQ points into a binary bitstring.
        
        Returns:
            List of binary bits [m0, m1, m2, m3].
        """
        if len(iq_points) != self.num_qubits:
            raise ValueError(f"Expected {self.num_qubits} IQ points, got {len(iq_points)}")
            
        return [
            self.classifiers[i].classify(iq_points[i])
            for i in range(self.num_qubits)
        ]

    def get_calibration_parameters(self) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
        """
        Get centroids mu_0, mu_1 and pooled noise variances for all channels.
        
        Returns:
            (mu_0_list, mu_1_list, noise_vars_list)
        """
        mu_0 = [c.mu_0 for c in self.classifiers]
        mu_1 = [c.mu_1 for c in self.classifiers]
        noise_vars = [(c.var_0 + c.var_1) / 2.0 for c in self.classifiers]
        return mu_0, mu_1, noise_vars

    def compute_assignment_matrix(
        self,
        true_states: List[List[int]],
        measured_states: List[List[int]],
    ) -> np.ndarray:
        """
        Compute the 16x16 (or 2^N x 2^N) state assignment matrix:
        M_jk = P(measured = k | prepared = j)
        """
        matrix_size = 1 << self.num_qubits  # 2^4 = 16
        counts = np.zeros((matrix_size, matrix_size), dtype=float)
        prepared_totals = np.zeros(matrix_size, dtype=float)

        for prep, meas in zip(true_states, measured_states):
            prep_idx = sum(bit << (self.num_qubits - 1 - idx) for idx, bit in enumerate(prep))
            meas_idx = sum(bit << (self.num_qubits - 1 - idx) for idx, bit in enumerate(meas))
            counts[prep_idx, meas_idx] += 1.0
            prepared_totals[prep_idx] += 1.0

        assignment_matrix = np.zeros((matrix_size, matrix_size), dtype=float)
        for j in range(matrix_size):
            if prepared_totals[j] > 0:
                assignment_matrix[j, :] = counts[j, :] / prepared_totals[j]
            else:
                assignment_matrix[j, j] = 1.0

        return assignment_matrix

    def compute_multi_tier_metrics(
        self,
        true_states: List[List[int]],
        measured_states: List[List[int]],
    ) -> Dict[str, Any]:
        """
        Compute comprehensive 3-level assignment metrics:
        A. Per-ancilla assignment fidelity F_k = 0.5 * [P(0|0) + P(1|1)]
        B. Full-syndrome exact fidelity F_syn = P(s_hat = s)
        C. Hamming distance distribution P(d_H = m) for m=0..num_qubits
        """
        n = len(true_states)
        if n == 0:
            return {
                "per_ancilla_fidelities": [1.0] * self.num_qubits,
                "mean_per_ancilla_fidelity": 1.0,
                "full_syndrome_fidelity": 1.0,
                "hamming_distribution": {0: 1.0},
            }

        true_arr = np.array(true_states)
        meas_arr = np.array(measured_states)

        # 1. Per-ancilla fidelities
        per_ancilla_fid = []
        for q in range(self.num_qubits):
            y_t = true_arr[:, q]
            y_m = meas_arr[:, q]
            mask_0 = (y_t == 0)
            p_0_given_0 = np.mean(y_m[mask_0] == 0) if np.sum(mask_0) > 0 else 1.0
            mask_1 = (y_t == 1)
            p_1_given_1 = np.mean(y_m[mask_1] == 1) if np.sum(mask_1) > 0 else 1.0
            f_q = 0.5 * (p_0_given_0 + p_1_given_1)
            per_ancilla_fid.append(float(f_q))

        # 2. Full syndrome fidelity
        matches = np.all(true_arr == meas_arr, axis=1)
        full_syndrome_fid = float(np.mean(matches))

        # 3. Hamming distance distribution
        hamming_dists = np.sum(true_arr != meas_arr, axis=1)
        dist_counts = {m: float(np.mean(hamming_dists == m)) for m in range(self.num_qubits + 1)}

        return {
            "per_ancilla_fidelities": per_ancilla_fid,
            "mean_per_ancilla_fidelity": float(np.mean(per_ancilla_fid)),
            "full_syndrome_fidelity": full_syndrome_fid,
            "hamming_distribution": dist_counts,
        }
