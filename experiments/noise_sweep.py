"""
Experiment B: Readout AWGN Noise Sweep & Hard vs Soft Decoding Comparison.

Evaluates the impact of increasing AWGN noise (sigma = 0.2 to 6.0) on:
1. 4-Ancilla IQ cluster separation and classification boundaries.
2. 16x16 multi-ancilla readout assignment matrix & Hamming distance distributions.
3. Syndrome extraction accuracy.
4. Logical Error Rate P_L for Hard-Decision vs Soft-MAP decoding with 95% Wilson CIs.
"""

import os
import numpy as np
from typing import Dict, List, Any, Optional
from readout.pipeline import ReadoutQECPipeline
from analysis.metrics import (
    calculate_logical_error_rate,
    calculate_syndrome_accuracy,
    calculate_syndrome_hamming_distribution,
)
from analysis.plots import (
    plot_noise_sweep,
    plot_soft_vs_hard_comparison,
    plot_iq_clusters,
    plot_assignment_matrix,
    plot_syndrome_confusion_matrix,
)


def run_noise_sweep(
    noise_stds: Optional[List[float]] = None,
    num_shots_per_point: int = 500,
    save_plots: bool = True,
    output_dir: str = "results",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Execute noise sweep experiment comparing Hard vs Soft decoding.
    """
    if noise_stds is None:
        noise_stds = [0.2, 0.8, 1.5, 2.2, 2.8, 3.5, 4.2, 5.0, 6.0]

    readout_fidelities = []
    syndrome_accuracies = []
    pl_hard_list = []
    ci_hard_list = []
    pl_soft_list = []
    ci_soft_list = []
    mean_fid_hard_list = []
    mean_fid_soft_list = []

    last_assignment_matrix = None
    last_syndrome_confusion = None
    last_pipeline = None

    if verbose:
        print("\n" + "=" * 95)
        print("  EXPERIMENT B: AWGN NOISE SWEEP & HARD vs SOFT MAP DECODING (95% Wilson CI)")
        print("=" * 95)
        print(f"{'Noise (sigma)':<14} | {'Readout Fid (%)':<16} | {'Syn Acc (%)':<14} | {'Hard P_L (%)':<16} | {'Soft P_L (%)':<16} | {'Soft Gain'}")
        print("-" * 95)

    for sigma in noise_stds:
        pipeline = ReadoutQECPipeline(
            num_channels=4,
            noise_std=sigma,
            crosstalk_strength=0.01,
            frequency_spacing=50.0e6,
        )
        last_pipeline = pipeline

        # 1. Measure 16x16 readout assignment matrix across all 16 syndrome basis states
        true_states = []
        meas_states = []
        shots_per_state = max(10, num_shots_per_point // 16)
        for state_idx in range(16):
            bit_state = [(state_idx >> (3 - b)) & 1 for b in range(4)]
            for _ in range(shots_per_state):
                meas_bits, _, _ = pipeline.read_ancillas_through_hardware(bit_state)
                true_states.append(bit_state)
                meas_states.append(meas_bits)

        assignment_mat = pipeline.classifier.compute_assignment_matrix(true_states, meas_states)
        metrics_3tier = pipeline.classifier.compute_multi_tier_metrics(true_states, meas_states)
        ro_fidelity = metrics_3tier["full_syndrome_fidelity"]
        readout_fidelities.append(ro_fidelity)

        # 2. Run Monte Carlo QEC shots for Hard and Soft decoding
        true_syns = []
        meas_syns = []
        fids_hard = []
        fids_soft = []

        for _ in range(num_shots_per_point):
            # Sample random single-qubit error
            res_hard = pipeline.run_single_qec_shot(decoder_mode="hard")
            true_syns.append(res_hard.true_syndrome)
            meas_syns.append(res_hard.measured_syndrome)
            fids_hard.append(res_hard.logical_fidelity)

            # Soft decoding on the exact same analog IQ observation
            res_soft = pipeline.run_single_qec_shot(
                pauli_error=res_hard.true_error,
                decoder_mode="soft"
            )
            fids_soft.append(res_soft.logical_fidelity)

        syn_acc, syn_conf, _, _ = calculate_syndrome_accuracy(true_syns, meas_syns)
        p_l_h, mean_f_h, ci_low_h, ci_high_h = calculate_logical_error_rate(fids_hard)
        p_l_s, mean_f_s, ci_low_s, ci_high_s = calculate_logical_error_rate(fids_soft)

        syndrome_accuracies.append(syn_acc)
        pl_hard_list.append(p_l_h)
        ci_hard_list.append((ci_low_h, ci_high_h))
        pl_soft_list.append(p_l_s)
        ci_soft_list.append((ci_low_s, ci_high_s))
        mean_fid_hard_list.append(mean_f_h)
        mean_fid_soft_list.append(mean_f_s)

        last_assignment_matrix = assignment_mat
        last_syndrome_confusion = syn_conf

        gain = max(0.0, (p_l_h - p_l_s) * 100.0)
        gain_str = f"+{gain:.2f}%" if gain > 0 else "0.00%"

        if verbose:
            print(f"{sigma:<14.3f} | {ro_fidelity * 100:<16.2f} | {syn_acc * 100:<14.2f} | {p_l_h * 100:<5.2f} [{ci_low_h*100:4.1f}-{ci_high_h*100:4.1f}]% | {p_l_s * 100:<5.2f} [{ci_low_s*100:4.1f}-{ci_high_s*100:4.1f}]% | {gain_str}")

    if verbose:
        print("-" * 95 + "\n")

    # Generate and save figures
    if save_plots:
        fig_dir = os.path.join(output_dir, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        
        plot_noise_sweep(
            noise_stds=noise_stds,
            readout_fidelities=readout_fidelities,
            logical_error_rates_hard=pl_hard_list,
            ci_hard=ci_hard_list,
            logical_error_rates_soft=pl_soft_list,
            ci_soft=ci_soft_list,
            save_path=os.path.join(fig_dir, "noise_sweep.png"),
        )
        plot_soft_vs_hard_comparison(
            noise_stds=noise_stds,
            pl_hard=pl_hard_list,
            ci_hard=ci_hard_list,
            pl_soft=pl_soft_list,
            ci_soft=ci_soft_list,
            save_path=os.path.join(fig_dir, "soft_vs_hard_comparison.png"),
        )
        if last_pipeline is not None:
            cal_0, cal_1 = last_pipeline.calibration_data
            plot_iq_clusters(
                iq_data_0=cal_0,
                iq_data_1=cal_1,
                save_path=os.path.join(fig_dir, "iq_clusters.png"),
            )
        if last_assignment_matrix is not None:
            plot_assignment_matrix(
                assignment_matrix=last_assignment_matrix,
                save_path=os.path.join(fig_dir, "assignment_matrix_16x16.png"),
            )
        if last_syndrome_confusion is not None:
            plot_syndrome_confusion_matrix(
                confusion_matrix=last_syndrome_confusion,
                save_path=os.path.join(fig_dir, "syndrome_confusion_16x16.png"),
            )

    return {
        "noise_stds": noise_stds,
        "readout_fidelities": readout_fidelities,
        "syndrome_accuracies": syndrome_accuracies,
        "logical_error_rates_hard": pl_hard_list,
        "ci_hard": ci_hard_list,
        "logical_error_rates_soft": pl_soft_list,
        "ci_soft": ci_soft_list,
        "mean_logical_fidelities_hard": mean_fid_hard_list,
        "mean_logical_fidelities_soft": mean_fid_soft_list,
    }


if __name__ == "__main__":
    run_noise_sweep(num_shots_per_point=200, verbose=True)
