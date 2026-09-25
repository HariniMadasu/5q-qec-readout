"""
Metrics and Statistical Analysis Module for QEC and Multiplexed Readout.

Calculates:
- Logical Error Rate (P_L) with 95% Wilson score confidence intervals.
- Logical State Fidelity (F_L).
- 16x16 Syndrome extraction confusion matrices and accuracy.
- Syndrome Hamming-distance distributions P(d_H = m) for m=0..4.
- Per-ancilla assignment fidelities F_k.
- Comprehensive Error Budget Decomposition.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional, Any


def calculate_wilson_confidence_interval(
    num_successes: int,
    num_trials: int,
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """
    Calculate the Wilson score confidence interval for a binomial proportion:
    CI = [ (p_hat + z^2/(2n) +/- z * sqrt(p_hat*(1-p_hat)/n + z^2/(4n^2))) ] / (1 + z^2/n)
    
    Args:
        num_successes: Number of success events (or failure events) k.
        num_trials: Total number of trials n.
        confidence: Confidence level (default: 0.95 for 95% CI).
        
    Returns:
        (p_hat, ci_lower, ci_upper)
    """
    if num_trials <= 0:
        return 0.0, 0.0, 0.0

    p_hat = float(num_successes) / float(num_trials)
    
    # Critical value z for standard normal distribution
    if np.isclose(confidence, 0.95):
        z = 1.959963984540054
    elif np.isclose(confidence, 0.99):
        z = 2.5758293035489004
    elif np.isclose(confidence, 0.90):
        z = 1.6448536269514722
    else:
        from scipy import stats
        z = stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0)

    denominator = 1.0 + (z ** 2) / num_trials
    center = (p_hat + (z ** 2) / (2.0 * num_trials)) / denominator
    spread = (z * np.sqrt((p_hat * (1.0 - p_hat) / num_trials) + ((z ** 2) / (4.0 * (num_trials ** 2))))) / denominator

    ci_lower = max(0.0, center - spread)
    ci_upper = min(1.0, center + spread)
    return p_hat, float(ci_lower), float(ci_upper)


def calculate_state_fidelity(state_a: np.ndarray, state_b: np.ndarray) -> float:
    """Calculate quantum state fidelity F = |<state_a | state_b>|^2."""
    overlap = np.vdot(state_a, state_b)
    return float(np.abs(overlap) ** 2)


def calculate_logical_error_rate(
    fidelities: List[float],
    threshold: float = 0.99,
    confidence: float = 0.95,
) -> Tuple[float, float, float, float]:
    """
    Compute Logical Error Rate (P_L), mean fidelity, and 95% Wilson confidence intervals.
    
    Returns:
        (p_l, mean_fidelity, ci_lower, ci_upper)
    """
    if not fidelities:
        return 0.0, 1.0, 0.0, 0.0
        
    arr = np.array(fidelities)
    errors = int(np.sum(arr < threshold))
    n = len(arr)
    p_l, ci_low, ci_high = calculate_wilson_confidence_interval(errors, n, confidence)
    mean_fid = float(np.mean(arr))
    return p_l, mean_fid, ci_low, ci_high


def calculate_syndrome_accuracy(
    true_syndromes: List[Tuple[int, int, int, int]],
    measured_syndromes: List[Tuple[int, int, int, int]],
    confidence: float = 0.95,
) -> Tuple[float, np.ndarray, float, float]:
    """
    Compute syndrome accuracy, 16x16 confusion matrix, and 95% confidence interval.
    
    Returns:
        (syndrome_accuracy, 16x16 confusion matrix, ci_lower, ci_upper)
    """
    n = len(true_syndromes)
    if n == 0:
        return 1.0, np.eye(16), 1.0, 1.0
        
    correct = 0
    confusion = np.zeros((16, 16), dtype=float)
    
    for t_syn, m_syn in zip(true_syndromes, measured_syndromes):
        t_idx = (t_syn[0] << 3) | (t_syn[1] << 2) | (t_syn[2] << 1) | t_syn[3]
        m_idx = (m_syn[0] << 3) | (m_syn[1] << 2) | (m_syn[2] << 1) | m_syn[3]
        confusion[t_idx, m_idx] += 1.0
        if t_idx == m_idx:
            correct += 1
            
    # Normalize rows of confusion matrix: P(s_meas = k | s_true = j)
    row_sums = confusion.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    norm_confusion = confusion / row_sums
    
    acc, ci_low, ci_high = calculate_wilson_confidence_interval(correct, n, confidence)
    return acc, norm_confusion, ci_low, ci_high


def calculate_syndrome_hamming_distribution(
    true_syndromes: List[Tuple[int, int, int, int]],
    measured_syndromes: List[Tuple[int, int, int, int]],
    num_ancillas: int = 4,
) -> Dict[int, float]:
    """
    Compute the probability distribution of Hamming distances P(d_H(s_hat, s) = m) for m=0..num_ancillas.
    """
    n = len(true_syndromes)
    if n == 0:
        return {0: 1.0}

    t_arr = np.array(true_syndromes)
    m_arr = np.array(measured_syndromes)
    dists = np.sum(t_arr != m_arr, axis=1)

    dist_probs = {}
    for m in range(num_ancillas + 1):
        dist_probs[m] = float(np.mean(dists == m))
    return dist_probs


def calculate_per_ancilla_fidelities(
    true_bits: np.ndarray,
    measured_bits: np.ndarray,
) -> List[float]:
    """
    Compute assignment fidelity F_k for each ancilla channel:
    F_k = 0.5 * (P(0|0) + P(1|1))
    """
    num_channels = true_bits.shape[1]
    fidelities = []
    
    for q in range(num_channels):
        y_true = true_bits[:, q]
        y_meas = measured_bits[:, q]
        
        mask_0 = (y_true == 0)
        p_0_given_0 = np.mean(y_meas[mask_0] == 0) if np.sum(mask_0) > 0 else 1.0
        mask_1 = (y_true == 1)
        p_1_given_1 = np.mean(y_meas[mask_1] == 1) if np.sum(mask_1) > 0 else 1.0
        
        f_q = 0.5 * (p_0_given_0 + p_1_given_1)
        fidelities.append(float(f_q))
        
    return fidelities
