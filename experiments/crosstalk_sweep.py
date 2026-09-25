"""
Experiment C: Resonator Crosstalk Leakage Sweep.

Evaluates the impact of nearest-neighbor and next-nearest neighbor crosstalk coupling (c_0 = 0% to 15%) on:
1. Multi-channel IQ signal leakage across the 4 syndrome ancillas.
2. Readout assignment fidelity.
3. Syndrome extraction accuracy.
4. Logical Error Rate (P_L) of the [[5,1,3]] code with 95% Wilson confidence intervals.
"""

import os
import numpy as np
from typing import Dict, List, Any, Optional
from readout.pipeline import ReadoutQECPipeline
from analysis.metrics import (
    calculate_logical_error_rate,
    calculate_syndrome_accuracy,
)
from analysis.plots import plot_crosstalk_sweep


def run_crosstalk_sweep(
    crosstalk_strengths: Optional[List[float]] = None,
    noise_std: float = 2.5,
    num_shots_per_point: int = 500,
    save_plots: bool = True,
    output_dir: str = "results",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Execute crosstalk sweep experiment.
    """
    if crosstalk_strengths is None:
        crosstalk_strengths = [0.00, 0.01, 0.02, 0.03, 0.05, 0.07, 0.09, 0.12, 0.15]

    readout_fidelities = []
    syndrome_accuracies = []
    logical_error_rates = []
    ci_rates = []
    mean_logical_fidelities = []

    if verbose:
        print("\n" + "=" * 85)
        print(f"  EXPERIMENT C: RESONATOR CROSSTALK SWEEP (Noise std sigma={noise_std}, 95% Wilson CI)")
        print("=" * 85)
        print(f"{'Crosstalk (%)':<15} | {'Readout Fid (%)':<16} | {'Syndrome Acc (%)':<17} | {'Logical P_L (95% CI)':<22} | {'Mean Fid'}")
        print("-" * 85)

    for c_val in crosstalk_strengths:
        pipeline = ReadoutQECPipeline(
            num_channels=4,
            noise_std=noise_std,
            crosstalk_strength=c_val,
            frequency_spacing=50.0e6,
        )

        # 1. Readout assignment matrix fidelity
        true_states = []
        meas_states = []
        shots_per_state = max(10, num_shots_per_point // 16)
        for state_idx in range(16):
            bit_state = [(state_idx >> (3 - b)) & 1 for b in range(4)]
            for _ in range(shots_per_state):
                meas_bits, _, _ = pipeline.read_ancillas_through_hardware(bit_state)
                true_states.append(bit_state)
                meas_states.append(meas_bits)

        metrics = pipeline.classifier.compute_multi_tier_metrics(true_states, meas_states)
        ro_fidelity = metrics["full_syndrome_fidelity"]
        readout_fidelities.append(ro_fidelity)

        # 2. QEC Monte Carlo
        true_syns = []
        meas_syns = []
        fidelities = []

        for _ in range(num_shots_per_point):
            res = pipeline.run_single_qec_shot()
            true_syns.append(res.true_syndrome)
            meas_syns.append(res.measured_syndrome)
            fidelities.append(res.logical_fidelity)

        syn_acc, _, _, _ = calculate_syndrome_accuracy(true_syns, meas_syns)
        p_l, mean_fid, ci_low, ci_high = calculate_logical_error_rate(fidelities)

        syndrome_accuracies.append(syn_acc)
        logical_error_rates.append(p_l)
        ci_rates.append((ci_low, ci_high))
        mean_logical_fidelities.append(mean_fid)

        if verbose:
            print(f"{c_val * 100:<15.1f} | {ro_fidelity * 100:<16.2f} | {syn_acc * 100:<17.2f} | {p_l * 100:<5.2f} [{ci_low*100:4.1f}-{ci_high*100:4.1f}]% | {mean_fid:.4f}")

    if verbose:
        print("-" * 85 + "\n")

    if save_plots:
        fig_dir = os.path.join(output_dir, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        plot_crosstalk_sweep(
            crosstalk_percentages=[c * 100.0 for c in crosstalk_strengths],
            readout_fidelities=readout_fidelities,
            logical_error_rates=logical_error_rates,
            ci_rates=ci_rates,
            save_path=os.path.join(fig_dir, "crosstalk_sweep.png"),
        )

    return {
        "crosstalk_strengths": crosstalk_strengths,
        "readout_fidelities": readout_fidelities,
        "syndrome_accuracies": syndrome_accuracies,
        "logical_error_rates": logical_error_rates,
        "ci_rates": ci_rates,
        "mean_logical_fidelities": mean_logical_fidelities,
    }


if __name__ == "__main__":
    run_crosstalk_sweep(num_shots_per_point=200, verbose=True)
