"""
Main Execution and CLI Entry Point for 5-Qubit QEC & Multiplexed Syndrome Readout Simulator.

Usage:
    python main.py --experiment baseline
    python main.py --experiment verification
    python main.py --experiment noise --shots 1000
    python main.py --experiment crosstalk
    python main.py --experiment frequency
    python main.py --experiment joint --shots 500
    python main.py --experiment all --output-dir results/
"""

import argparse
import os
import sys
import time

from experiments.circuit_verification import run_circuit_verification_experiment
from experiments.baseline import run_baseline_experiment
from experiments.noise_sweep import run_noise_sweep
from experiments.crosstalk_sweep import run_crosstalk_sweep
from experiments.frequency_sweep import run_frequency_sweep
from experiments.joint_sweep import run_joint_sweep


def print_banner():
    banner = r"""
================================================================================
   5-QUBIT [[5,1,3]] QUANTUM ERROR CORRECTION & MULTIPLEXED READOUT SIMULATOR
================================================================================
  - Quantum Architecture: 5 Data Qubits + 4 Syndrome Ancillas (9 Qubits Total)
  - Stabilizer Circuit: Exact 9-Qubit Unitary Entangling Network for (S1..S4)
  - Readout Model: 4-Channel Dispersive Jaynes-Cummings Resonator Array (FDM)
  - Dynamics: Resonator Ring-Up, Time-Resolved T1 Relaxation, Lorentzian Crosstalk
  - Signal Processing: DDC, Matched LPF Integration, 2D Gaussian Likelihood Receiver
  - Decoders: Hard-Decision LUT vs Analog Soft-MAP Likelihood Error Identification
================================================================================
"""
    print(banner)


def main():
    parser = argparse.ArgumentParser(
        description="5-Qubit Quantum Error Correction with Frequency-Multiplexed Syndrome Readout Simulator"
    )
    parser.add_argument(
        "--experiment",
        "-e",
        choices=["baseline", "verification", "noise", "crosstalk", "frequency", "joint", "all"],
        default="all",
        help="Experiment to run: baseline, verification, noise, crosstalk, frequency, joint, or all.",
    )
    parser.add_argument(
        "--shots",
        "--samples",
        "-s",
        type=int,
        default=500,
        dest="shots",
        help="Number of Monte Carlo simulation shots/samples per experimental parameter point (default: 500).",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="results",
        help="Directory where results and figures will be saved (default: results).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable generating and saving graphical plots.",
    )

    args = parser.parse_args()
    print_banner()

    os.makedirs(args.output_dir, exist_ok=True)
    fig_dir = os.path.join(args.output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    start_time = time.time()
    save_plots = not args.no_plots

    if args.experiment in ["verification"]:
        print("\n>>> Running Dedicated 9-Qubit Stabilizer Circuit Verification...")
        run_circuit_verification_experiment(verbose=True)

    if args.experiment in ["baseline", "all"]:
        print("\n>>> Running Experiment A: Ideal QEC Baseline & Multi-State Superpositions...")
        run_baseline_experiment(verbose=True)

    if args.experiment in ["noise", "all"]:
        print("\n>>> Running Experiment B: AWGN Noise Sweep & Hard vs Soft Decoding...")
        run_noise_sweep(
            num_shots_per_point=args.shots,
            save_plots=save_plots,
            output_dir=args.output_dir,
            verbose=True,
        )

    if args.experiment in ["crosstalk", "all"]:
        print("\n>>> Running Experiment C: Resonator Crosstalk Sweep...")
        run_crosstalk_sweep(
            num_shots_per_point=args.shots,
            save_plots=save_plots,
            output_dir=args.output_dir,
            verbose=True,
        )

    if args.experiment in ["frequency", "all"]:
        print("\n>>> Running Experiment D: Frequency Spacing Sweep (Delta_f / kappa)...")
        run_frequency_sweep(
            num_shots_per_point=args.shots,
            save_plots=save_plots,
            output_dir=args.output_dir,
            verbose=True,
        )

    if args.experiment in ["joint", "all"]:
        print("\n>>> Running Experiment E: 2D Joint AWGN Noise x Crosstalk Heatmap...")
        run_joint_sweep(
            num_shots_per_cell=min(args.shots, 400),
            save_plots=save_plots,
            output_dir=args.output_dir,
            verbose=True,
        )

    elapsed = time.time() - start_time
    print("=" * 80)
    print(f"  All requested simulations completed successfully in {elapsed:.2f} seconds.")
    if save_plots:
        print(f"  Generated figures saved to: {os.path.abspath(fig_dir)}/")
        for f in sorted(os.listdir(fig_dir)):
            if f.endswith(".png"):
                print(f"    - {f}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
