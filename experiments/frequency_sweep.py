"""
Experiment D: Resonator Frequency Spacing Sweep (Delta_f / kappa).

Evaluates the effect of channel frequency spacing Delta_f relative to resonator linewidth kappa on:
1. Inter-channel spectral overlap and filter roll-off leakage across the 4 syndrome ancillas.
2. Readout assignment fidelity.
3. Syndrome extraction accuracy.
4. Logical Error Rate (P_L) with 95% Wilson confidence intervals.
"""

import os
import numpy as np
from typing import Dict, List, Any, Optional
from readout.pipeline import ReadoutQECPipeline
from readout.multiplexing import compute_power_spectral_density
from analysis.metrics import (
    calculate_logical_error_rate,
    calculate_syndrome_accuracy,
)
from analysis.plots import (
    plot_frequency_spacing_sweep,
    plot_multiplexed_waveform_and_spectrum,
)


def run_frequency_sweep(
    frequency_spacings_mhz: Optional[List[float]] = None,
    linewidth_mhz: float = 2.0,
    noise_std: float = 2.0,
    num_shots_per_point: int = 500,
    save_plots: bool = True,
    output_dir: str = "results",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Execute frequency spacing sweep experiment.
    """
    if frequency_spacings_mhz is None:
        frequency_spacings_mhz = [4.0, 8.0, 12.0, 20.0, 30.0, 40.0, 50.0, 70.0, 100.0]

    readout_fidelities = []
    syndrome_accuracies = []
    logical_error_rates = []
    ci_rates = []
    mean_logical_fidelities = []

    last_pipeline = None

    if verbose:
        print("\n" + "=" * 85)
        print(f"  EXPERIMENT D: FREQUENCY SPACING SWEEP (Delta_f) (Linewidth kappa={linewidth_mhz} MHz, 95% Wilson CI)")
        print("=" * 85)
        print(f"{'Spacing (MHz)':<15} | {'Delta_f / kappa':<16} | {'Readout Fid (%)':<16} | {'Logical P_L (95% CI)':<22} | {'Mean Fid'}")
        print("-" * 85)

    for df_mhz in frequency_spacings_mhz:
        df_hz = df_mhz * 1.0e6
        kappa_hz = linewidth_mhz * 1.0e6

        pipeline = ReadoutQECPipeline(
            num_channels=4,
            frequency_spacing=df_hz,
            linewidth=kappa_hz,
            noise_std=noise_std,
            crosstalk_strength=0.01,
        )
        last_pipeline = pipeline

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

        ratio = df_mhz / linewidth_mhz
        if verbose:
            print(f"{df_mhz:<15.1f} | {ratio:<16.1f} | {ro_fidelity * 100:<16.2f} | {p_l * 100:<5.2f} [{ci_low*100:4.1f}-{ci_high*100:4.1f}]% | {mean_fid:.4f}")

    if verbose:
        print("-" * 85 + "\n")

    if save_plots:
        fig_dir = os.path.join(output_dir, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        plot_frequency_spacing_sweep(
            spacings_mhz=frequency_spacings_mhz,
            readout_fidelities=readout_fidelities,
            logical_error_rates=logical_error_rates,
            linewidth_mhz=linewidth_mhz,
            ci_rates=ci_rates,
            save_path=os.path.join(fig_dir, "frequency_spacing_sweep.png"),
        )

        # Generate sample PSD spectrum for 50 MHz spacing
        sample_pipeline = ReadoutQECPipeline(
            num_channels=4,
            frequency_spacing=50.0e6,
            linewidth=kappa_hz,
            noise_std=noise_std,
        )
        _, _, sample_rx = sample_pipeline.read_ancillas_through_hardware([0, 1, 0, 1])
        freqs, psd_db = compute_power_spectral_density(sample_rx, sample_pipeline.signal_gen.sampling_rate)
        
        ch_freqs = [f / 1e6 for f in sample_pipeline.array.get_all_baseband_frequencies()]
        plot_multiplexed_waveform_and_spectrum(
            time_array_ns=sample_pipeline.signal_gen.time_array * 1e9,
            multiplexed_signal=sample_rx,
            freqs_mhz=freqs / 1e6,
            psd_db=psd_db,
            channel_freqs_mhz=ch_freqs,
            save_path=os.path.join(fig_dir, "multiplexed_spectrum.png"),
        )

    return {
        "frequency_spacings_mhz": frequency_spacings_mhz,
        "readout_fidelities": readout_fidelities,
        "syndrome_accuracies": syndrome_accuracies,
        "logical_error_rates": logical_error_rates,
        "ci_rates": ci_rates,
        "mean_logical_fidelities": mean_logical_fidelities,
    }


if __name__ == "__main__":
    run_frequency_sweep(num_shots_per_point=200, verbose=True)
