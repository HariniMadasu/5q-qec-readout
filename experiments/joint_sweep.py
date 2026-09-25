"""
Experiment E: 2D Joint AWGN Noise x Crosstalk Leakage Sweep.

Evaluates the non-linear coupled interaction between:
1. AWGN Noise Standard Deviation (sigma): 0.5 to 6.0
2. Nearest-Neighbor Crosstalk Coupling (c_0): 0% to 15%

Reveals the physical phase space where crosstalk is benign at high SNR (low sigma)
but sharply degrades logical fidelity near the classifier decision boundary.
Generates a 2D colormap heatmap with contour lines.
"""

import os
import numpy as np
from typing import Dict, List, Any, Optional
from readout.pipeline import ReadoutQECPipeline
from analysis.metrics import calculate_logical_error_rate
from analysis.plots import plot_joint_noise_crosstalk_heatmap


def run_joint_sweep(
    noise_grid: Optional[List[float]] = None,
    crosstalk_grid: Optional[List[float]] = None,
    num_shots_per_cell: int = 400,
    decoder_mode: str = "hard",
    save_plots: bool = True,
    output_dir: str = "results",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Execute 2D joint sweep over noise and crosstalk grids.
    """
    if noise_grid is None:
        noise_grid = [0.5, 1.5, 2.5, 3.5, 4.5, 6.0]
    if crosstalk_grid is None:
        crosstalk_grid = [0.00, 0.02, 0.05, 0.08, 0.12, 0.15]

    n_rows = len(noise_grid)
    n_cols = len(crosstalk_grid)
    pl_matrix = np.zeros((n_rows, n_cols), dtype=float)

    if verbose:
        print("\n" + "=" * 80)
        print(f"  EXPERIMENT E: 2D JOINT AWGN NOISE x CROSSTALK SWEEP ({decoder_mode.upper()} DECODING)")
        print("=" * 80)
        print(f"Grid size: {n_rows} noise points x {n_cols} crosstalk points ({n_rows * n_cols} total cells)")
        print(f"Monte Carlo shots per cell: {num_shots_per_cell}")
        print("-" * 80)
        header = f"{'Noise (sigma)':<15} | " + " | ".join([f"c={c*100:4.1f}%" for c in crosstalk_grid])
        print(header)
        print("-" * 80)

    for r_idx, sigma in enumerate(noise_grid):
        row_str = f"{sigma:<15.3f} | "
        for c_idx, c_val in enumerate(crosstalk_grid):
            pipeline = ReadoutQECPipeline(
                num_channels=4,
                noise_std=sigma,
                crosstalk_strength=c_val,
                frequency_spacing=50.0e6,
            )

            fidelities = []
            for _ in range(num_shots_per_cell):
                res = pipeline.run_single_qec_shot(decoder_mode=decoder_mode)
                fidelities.append(res.logical_fidelity)

            p_l, _, _, _ = calculate_logical_error_rate(fidelities)
            pl_matrix[r_idx, c_idx] = p_l
            row_str += f"{p_l * 100:6.2f}% | "

        if verbose:
            print(row_str)

    if verbose:
        print("-" * 80 + "\n")

    if save_plots:
        fig_dir = os.path.join(output_dir, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        plot_joint_noise_crosstalk_heatmap(
            noise_grid=noise_grid,
            crosstalk_grid=crosstalk_grid,
            pl_matrix=pl_matrix,
            save_path=os.path.join(fig_dir, "joint_noise_crosstalk_heatmap.png"),
        )

    return {
        "noise_grid": noise_grid,
        "crosstalk_grid": crosstalk_grid,
        "pl_matrix": pl_matrix,
    }


if __name__ == "__main__":
    run_joint_sweep(num_shots_per_cell=100, verbose=True)
