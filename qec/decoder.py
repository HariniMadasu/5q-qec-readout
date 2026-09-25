"""
5-Qubit Quantum Error Correction Code ([[5,1,3]]) - Decoders and Recovery.

Provides:
1. LookupTableDecoder: Hard-decision classical decoder mapping 4-bit syndromes to Pauli errors.
2. SoftMAPDecoder: Analog Maximum A Posteriori (MAP) likelihood decoder evaluating continuous
   multi-channel IQ observations against Pauli error priors:
   hat{E} = argmax_E [ log P(E) + sum_{k=1}^4 log P(IQ_k | s_k(E)) ]
3. Error recovery on statevectors and logical fidelity computation.
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
from qec.stabilizers import (
    generate_theoretical_lut,
    calculate_theoretical_syndrome,
    get_code_projector,
    PAULI_DICT,
)
from qec.errors import (
    ALL_SINGLE_QUBIT_ERRORS,
    apply_error_to_statevector,
    get_error_string,
)
from qec.syndrome import extract_syndrome_projective
from qec.encoder import get_logical_zero_statevector


class LookupTableDecoder:
    """
    Hard-Decision Lookup Table Decoder for the [[5,1,3]] code.
    Maps 4-bit binary syndromes (s1, s2, s3, s4) to predicted Pauli errors (P, q).
    """

    def __init__(self, calibrate_dynamically: bool = True):
        self.lut: Dict[Tuple[int, int, int, int], Tuple[str, int]] = {}
        if calibrate_dynamically:
            self._calibrate_from_simulation()
        else:
            self.lut = generate_theoretical_lut()

    def _calibrate_from_simulation(self):
        """
        Calibrate the LUT by applying each of the 15 single-qubit errors
        and measuring the exact resulting syndrome on logical |0_L>.
        """
        psi0_l = get_logical_zero_statevector()
        for p_type, q_idx in ALL_SINGLE_QUBIT_ERRORS:
            corrupted_sv = apply_error_to_statevector(psi0_l, p_type, q_idx)
            syndrome = extract_syndrome_projective(corrupted_sv)
            self.lut[syndrome] = (p_type, q_idx)

    def decode(self, syndrome: Tuple[int, int, int, int]) -> Tuple[str, int]:
        """
        Decode a 4-bit syndrome tuple into an estimated error (Pauli, Qubit).
        """
        syn_tuple = tuple(int(x) for x in syndrome)
        if syn_tuple in self.lut:
            return self.lut[syn_tuple]
        return ("I", 0)

    def correct_statevector(
        self,
        corrupted_sv: np.ndarray,
        syndrome: Tuple[int, int, int, int]
    ) -> Tuple[np.ndarray, Tuple[str, int]]:
        """
        Given a corrupted statevector and its 4-bit syndrome, decode and apply correction.
        """
        p_type, q_idx = self.decode(syndrome)
        corrected_sv = apply_error_to_statevector(corrupted_sv, p_type, q_idx)
        return corrected_sv, (p_type, q_idx)

    def get_table(self) -> Dict[str, str]:
        """Return human-readable table of syndromes to errors."""
        res = {}
        for syn, (p, q) in sorted(self.lut.items()):
            syn_str = "".join(str(b) for b in syn)
            err_str = "No Error" if p == "I" else f"{p} on Q{q+1}"
            res[syn_str] = err_str
        return res


class SoftMAPDecoder:
    """
    Soft Maximum A Posteriori (MAP) Likelihood Decoder for the [[5,1,3]] code.
    Evaluates analog IQ observations from the 4 syndrome readout channels
    against Gaussian conditional likelihoods and physical Pauli error priors.
    """

    def __init__(
        self,
        mu_0: Optional[List[np.ndarray]] = None,
        mu_1: Optional[List[np.ndarray]] = None,
        noise_vars: Optional[List[float]] = None,
        physical_error_rate: float = 0.01,
        use_uniform_prior: bool = True,
    ):
        """
        Args:
            mu_0: List of 4 (2,) arrays representing |0> cluster centroids in IQ plane.
            mu_1: List of 4 (2,) arrays representing |1> cluster centroids in IQ plane.
            noise_vars: List of 4 noise variances sigma_k^2.
            physical_error_rate: Physical single-qubit error rate for prior calculation.
            use_uniform_prior: If True (default), uses uniform priors P(E) = 1/16 (Maximum Likelihood).
        """
        self.num_ancillas = 4
        self.mu_0 = mu_0 if mu_0 is not None else [np.array([1.0, 0.0]) for _ in range(4)]
        self.mu_1 = mu_1 if mu_1 is not None else [np.array([-1.0, 0.0]) for _ in range(4)]
        self.noise_vars = noise_vars if noise_vars is not None else [0.05 ** 2 for _ in range(4)]
        self.physical_error_rate = physical_error_rate
        self.use_uniform_prior = use_uniform_prior

        # Precompute expected syndrome for all 16 candidate errors
        self.candidate_errors: List[Tuple[str, int]] = ALL_SINGLE_QUBIT_ERRORS.copy()
        self.candidate_syndromes: List[Tuple[int, int, int, int]] = []
        for p_type, q_idx in self.candidate_errors:
            err_str = get_error_string(p_type, q_idx, 5)
            syn = calculate_theoretical_syndrome(err_str)
            self.candidate_syndromes.append(syn)

        # Precompute log-priors log P(E)
        self.log_priors = self._compute_log_priors()

    def set_calibration(
        self,
        mu_0: List[np.ndarray],
        mu_1: List[np.ndarray],
        noise_vars: Optional[List[float]] = None
    ):
        """Update calibration centroids and noise variances."""
        self.mu_0 = [np.array(m) for m in mu_0]
        self.mu_1 = [np.array(m) for m in mu_1]
        if noise_vars is not None:
            self.noise_vars = list(noise_vars)

    def _compute_log_priors(self) -> np.ndarray:
        """Compute log P(E) for all 16 candidate errors."""
        n_cands = len(self.candidate_errors)
        if self.use_uniform_prior:
            return np.full(n_cands, -np.log(n_cands))

        p = np.clip(self.physical_error_rate, 1e-6, 0.5)
        p_no_error = (1.0 - p) ** 5
        p_single = (1.0 - p_no_error) / 15.0

        priors = np.zeros(n_cands)
        for i, (p_type, _) in enumerate(self.candidate_errors):
            priors[i] = p_no_error if p_type == "I" else p_single

        priors = priors / np.sum(priors)
        return np.log(np.maximum(priors, 1e-15))

    def compute_log_likelihood(
        self,
        iq_points: List[Tuple[float, float]],
        candidate_idx: int
    ) -> float:
        """
        Compute total log-likelihood: log P(E) + sum_{k=0}^3 log P(IQ_k | s_k(E)).
        """
        syn = self.candidate_syndromes[candidate_idx]
        total_log_l = self.log_priors[candidate_idx]

        for k in range(self.num_ancillas):
            y_k = np.array(iq_points[k])
            expected_bit = syn[k]
            centroid = self.mu_0[k] if expected_bit == 0 else self.mu_1[k]
            var_k = max(self.noise_vars[k], 1e-8)

            dist_sq = np.sum((y_k - centroid) ** 2)
            total_log_l += -dist_sq / (2.0 * var_k)

        return float(total_log_l)

    def decode_soft(
        self,
        iq_points: List[Tuple[float, float]]
    ) -> Tuple[Tuple[str, int], Tuple[int, int, int, int], np.ndarray]:
        """
        Perform Soft MAP decoding given 4-channel continuous IQ points.
        
        Returns:
            (predicted_error, expected_syndrome, posterior_probabilities)
        """
        log_likelihoods = np.zeros(len(self.candidate_errors))
        for idx in range(len(self.candidate_errors)):
            log_likelihoods[idx] = self.compute_log_likelihood(iq_points, idx)

        max_log_l = np.max(log_likelihoods)
        exp_l = np.exp(log_likelihoods - max_log_l)
        posteriors = exp_l / np.sum(exp_l)

        best_idx = int(np.argmax(posteriors))
        predicted_error = self.candidate_errors[best_idx]
        expected_syndrome = self.candidate_syndromes[best_idx]

        return predicted_error, expected_syndrome, posteriors

    def correct_statevector(
        self,
        corrupted_sv: np.ndarray,
        iq_points: List[Tuple[float, float]]
    ) -> Tuple[np.ndarray, Tuple[str, int]]:
        """
        Given corrupted statevector and analog IQ points, decode via Soft MAP and apply correction.
        """
        predicted_error, _, _ = self.decode_soft(iq_points)
        p_type, q_idx = predicted_error
        corrected_sv = apply_error_to_statevector(corrupted_sv, p_type, q_idx)
        return corrected_sv, predicted_error


def compute_state_fidelity(state1: np.ndarray, state2: np.ndarray) -> float:
    """
    Compute quantum state fidelity F = |<state1 | state2>|^2 between two pure statevectors.
    """
    overlap = np.vdot(state1, state2)
    return float(np.abs(overlap) ** 2)


def is_logical_state_valid(
    target_state: np.ndarray,
    corrected_state: np.ndarray,
    fidelity_threshold: float = 0.99
) -> bool:
    """Check if corrected state matches the target logical state within fidelity threshold."""
    fid = compute_state_fidelity(target_state, corrected_state)
    return fid >= fidelity_threshold
