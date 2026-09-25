"""
Publication-Quality Plotting and Visualization Module.

Generates:
1. 2D IQ Scatter Plots with Decision Boundaries for 4 syndrome ancilla channels.
2. Multiplexed 4-Tone Time-Domain Waveforms & RF Power Spectral Density (PSD).
3. 16x16 Syndrome Assignment Matrix Heatmap with Multi-Tier Fidelities.
4. 16x16 Syndrome Confusion Matrix Heatmap.
5. Parameter Sweep Curves with 95% Wilson Confidence Intervals:
   - Noise Sweep: P_L vs Noise (sigma) comparing Hard vs Soft Decoding
   - Crosstalk Sweep: P_L vs Coupling (c_0)
   - Frequency Spacing Sweep: P_L vs Spacing (Delta_f / kappa)
6. 2D Phase-Space Heatmap: Logical Error Rate P_L(sigma, c_0)
7. Soft vs Hard Decision Comparison Curves
8. Syndrome Hamming Distance Distribution Bar Chart
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from typing import List, Tuple, Optional, Dict


def set_plot_style():
    """Configure modern, publication-grade Matplotlib aesthetic."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 14,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
        'lines.linewidth': 2.0,
        'lines.markersize': 6,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
    })


def plot_iq_clusters(
    iq_data_0: List[List[Tuple[float, float]]],
    iq_data_1: List[List[Tuple[float, float]]],
    save_path: str = "results/figures/iq_clusters.png",
):
    """Plot 2D IQ scatter diagrams for all 4 syndrome ancilla channels."""
    set_plot_style()
    num_channels = len(iq_data_0)
    fig, axes = plt.subplots(1, num_channels, figsize=(3.5 * num_channels, 3.5), sharex=True, sharey=True)

    if num_channels == 1:
        axes = [axes]

    colors = ['#1f77b4', '#d62728']  # Blue for |0>, Red for |1>

    for q in range(num_channels):
        ax = axes[q]
        pts_0 = np.array(iq_data_0[q])
        pts_1 = np.array(iq_data_1[q])

        ax.scatter(pts_0[:, 0], pts_0[:, 1], c=colors[0], alpha=0.5, s=15, label=r'$|0\rangle$ (Commuting)')
        ax.scatter(pts_1[:, 0], pts_1[:, 1], c=colors[1], alpha=0.5, s=15, label=r'$|1\rangle$ (Anti-comm)')

        mu0 = np.mean(pts_0, axis=0)
        mu1 = np.mean(pts_1, axis=0)
        ax.scatter(mu0[0], mu0[1], c='#0d3b66', s=70, marker='X', edgecolors='black', label=r'$\mu_0$')
        ax.scatter(mu1[0], mu1[1], c='#780000', s=70, marker='X', edgecolors='black', label=r'$\mu_1$')

        # Decision boundary
        mid = (mu0 + mu1) / 2.0
        diff = mu1 - mu0
        if np.linalg.norm(diff) > 1e-6:
            perp = np.array([-diff[1], diff[0]])
            perp = perp / np.linalg.norm(perp)
            line_pts = np.array([mid - 1.5 * perp, mid + 1.5 * perp])
            ax.plot(line_pts[:, 0], line_pts[:, 1], 'k--', linewidth=1.5, label='Boundary')

        ax.set_title(f"Ancilla $a_{q+1}$ ($S_{q+1}$)")
        ax.set_xlabel("In-Phase (I)")
        if q == 0:
            ax.set_ylabel("Quadrature (Q)")
            ax.legend(loc='upper right', framealpha=0.9, fontsize=8)

    fig.suptitle("Dispersive Readout IQ Clusters for Syndrome Ancillas $(S_1, S_2, S_3, S_4)$", y=1.03)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_multiplexed_waveform_and_spectrum(
    time_array_ns: np.ndarray,
    multiplexed_signal: np.ndarray,
    freqs_mhz: np.ndarray,
    psd_db: np.ndarray,
    channel_freqs_mhz: List[float],
    save_path: str = "results/figures/multiplexed_spectrum.png",
):
    """Plot time-domain multiplexed feedline waveform and power spectral density."""
    set_plot_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5))

    # Time-Domain
    ax1.plot(time_array_ns, np.real(multiplexed_signal), label=r'Re[$S(t)$] (I)', color='#2b5c8f', alpha=0.85)
    ax1.plot(time_array_ns, np.imag(multiplexed_signal), label=r'Im[$S(t)$] (Q)', color='#d95f02', alpha=0.7)
    ax1.set_title("Frequency-Multiplexed 4-Ancilla Feedline Waveform $S(t)$")
    ax1.set_xlabel("Time (ns)")
    ax1.set_ylabel("Amplitude (a.u.)")
    ax1.legend(loc='upper right')
    ax1.set_xlim([time_array_ns[0], min(time_array_ns[-1], 250)])

    # Frequency-Domain PSD
    ax2.plot(freqs_mhz, psd_db, color='#1b9e77', linewidth=1.8, label="Multiplexed PSD")
    for idx, f in enumerate(channel_freqs_mhz):
        ax2.axvline(f, color='#7570b3', linestyle=':', alpha=0.7)
        ax2.text(f, np.max(psd_db) - 6, f"$S_{idx+1}$\n{f:.0f}MHz", ha='center', fontsize=8,
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    ax2.set_title("Power Spectral Density (PSD) of 4-Channel Multiplexed Line")
    ax2.set_xlabel("Baseband Frequency (MHz)")
    ax2.set_ylabel("Power (dB)")
    ax2.set_ylim([np.max(psd_db) - 45, np.max(psd_db) + 5])

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_assignment_matrix(
    assignment_matrix: np.ndarray,
    save_path: str = "results/figures/assignment_matrix_16x16.png",
):
    """Plot 16x16 4-ancilla syndrome readout assignment matrix heatmap."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(8.0, 7.0))

    cax = ax.imshow(assignment_matrix, cmap='Blues', interpolation='nearest', vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(cax, fraction=0.046, pad=0.04)
    cbar.set_label(r'Assignment Probability $P(\hat{\mathbf{s}}=k \mid \mathbf{s}=j)$', rotation=270, labelpad=15)

    fid = np.trace(assignment_matrix) / assignment_matrix.shape[0]

    ax.set_title(f"4-Ancilla Syndrome Assignment Matrix ($16 \\times 16$)\nExact Full-Syndrome Fidelity: $F_{{\\mathrm{{syn}}}} = {fid*100:.2f}\\%$")
    ax.set_xlabel("Measured Syndrome Index $k$ ($|0000\\rangle \\dots |1111\\rangle$)")
    ax.set_ylabel("Prepared Syndrome Index $j$ ($|0000\\rangle \\dots |1111\\rangle$)")
    ax.set_xticks(range(16))
    ax.set_yticks(range(16))
    ax.set_xticklabels([f"{i:04b}" for i in range(16)], rotation=90, fontsize=8)
    ax.set_yticklabels([f"{i:04b}" for i in range(16)], fontsize=8)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_syndrome_confusion_matrix(
    confusion_matrix: np.ndarray,
    save_path: str = "results/figures/syndrome_confusion_16x16.png",
):
    """Plot 16x16 syndrome extraction confusion matrix heatmap."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(8.0, 7.0))

    cax = ax.imshow(confusion_matrix, cmap='magma_r', interpolation='nearest', vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(cax, fraction=0.046, pad=0.04)
    cbar.set_label(r'Syndrome Probability $P(\mathbf{s}_{\mathrm{meas}} \mid \mathbf{s}_{\mathrm{true}})$', rotation=270, labelpad=15)

    acc = np.trace(confusion_matrix) / confusion_matrix.shape[0]

    ax.set_title(f"Syndrome Extraction Confusion Matrix ($16 \\times 16$)\nSyndrome Accuracy: ${acc*100:.2f}\\%$")
    ax.set_xlabel("Measured Syndrome (0000 to 1111)")
    ax.set_ylabel("True Syndrome (0000 to 1111)")
    ax.set_xticks(range(16))
    ax.set_yticks(range(16))
    ax.set_xticklabels([f"{i:04b}" for i in range(16)], rotation=90, fontsize=8)
    ax.set_yticklabels([f"{i:04b}" for i in range(16)], fontsize=8)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_noise_sweep(
    noise_stds: List[float],
    readout_fidelities: List[float],
    logical_error_rates_hard: List[float],
    ci_hard: Optional[List[Tuple[float, float]]] = None,
    logical_error_rates_soft: Optional[List[float]] = None,
    ci_soft: Optional[List[Tuple[float, float]]] = None,
    save_path: str = "results/figures/noise_sweep.png",
):
    """Plot Readout Fidelity and Logical Error Rate (P_L) vs AWGN Noise with Wilson CIs."""
    set_plot_style()
    fig, ax1 = plt.subplots(figsize=(8.0, 5.5))

    color1 = '#1f77b4'
    ax1.set_xlabel(r'Readout Noise Standard Deviation $\sigma$')
    ax1.set_ylabel('Readout Fidelity $F_{RO}$', color=color1)
    line1 = ax1.plot(noise_stds, readout_fidelities, 'o-', color=color1, label='Readout Fidelity $F_{RO}$')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_ylim([-0.05, 1.05])

    ax2 = ax1.twinx()
    color_hard = '#d62728'
    color_soft = '#2ca02c'
    ax2.set_ylabel(r'Logical Error Rate $P_L$', color='black')

    # Hard decision curve with CI
    lines = line1
    line_hard = ax2.plot(noise_stds, logical_error_rates_hard, 's--', color=color_hard, label=r'Hard Decision $P_L$')
    lines = lines + line_hard
    if ci_hard is not None:
        lows = [c[0] for c in ci_hard]
        highs = [c[1] for c in ci_hard]
        ax2.fill_between(noise_stds, lows, highs, color=color_hard, alpha=0.15)

    # Soft decision curve with CI
    if logical_error_rates_soft is not None:
        line_soft = ax2.plot(noise_stds, logical_error_rates_soft, '^-', color=color_soft, label=r'Soft MAP $P_L$')
        lines = lines + line_soft
        if ci_soft is not None:
            lows_s = [c[0] for c in ci_soft]
            highs_s = [c[1] for c in ci_soft]
            ax2.fill_between(noise_stds, lows_s, highs_s, color=color_soft, alpha=0.15)

    ax2.tick_params(axis='y', labelcolor='black')
    ax2.set_ylim([-0.05, 1.05])

    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center left', framealpha=0.9)

    plt.title(r'AWGN Readout Noise Sweep: $F_{RO}$ and $P_L$ (95% Wilson CI)')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_crosstalk_sweep(
    crosstalk_percentages: List[float],
    readout_fidelities: List[float],
    logical_error_rates: List[float],
    ci_rates: Optional[List[Tuple[float, float]]] = None,
    save_path: str = "results/figures/crosstalk_sweep.png",
):
    """Plot Readout Fidelity and Logical Error Rate vs Crosstalk Coupling strength."""
    set_plot_style()
    fig, ax1 = plt.subplots(figsize=(7.5, 5.0))

    color1 = '#2ca02c'
    ax1.set_xlabel('Nearest-Neighbor Crosstalk Coupling $c_0$ (%)')
    ax1.set_ylabel('Readout Fidelity $F_{RO}$', color=color1)
    line1 = ax1.plot(crosstalk_percentages, readout_fidelities, 'o-', color=color1, label='Readout Fidelity')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_ylim([-0.05, 1.05])

    ax2 = ax1.twinx()
    color2 = '#9467bd'
    ax2.set_ylabel(r'Logical Error Rate $P_L$', color=color2)
    line2 = ax2.plot(crosstalk_percentages, logical_error_rates, '^-', color=color2, label=r'Logical Error Rate $P_L$')
    if ci_rates is not None:
        lows = [c[0] for c in ci_rates]
        highs = [c[1] for c in ci_rates]
        ax2.fill_between(crosstalk_percentages, lows, highs, color=color2, alpha=0.15)

    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim([-0.05, 1.05])

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center left', framealpha=0.9)

    plt.title(r'Resonator Crosstalk Leakage vs $F_{RO}$ and $P_L$ (95% Wilson CI)')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_frequency_spacing_sweep(
    spacings_mhz: List[float],
    readout_fidelities: List[float],
    logical_error_rates: List[float],
    linewidth_mhz: float = 2.0,
    ci_rates: Optional[List[Tuple[float, float]]] = None,
    save_path: str = "results/figures/frequency_spacing_sweep.png",
):
    """Plot Readout Fidelity and Logical Error Rate vs Frequency Spacing Delta_f."""
    set_plot_style()
    fig, ax1 = plt.subplots(figsize=(7.5, 5.0))

    color1 = '#ff7f0e'
    ax1.set_xlabel(r'Channel Frequency Spacing $\Delta f$ (MHz)')
    ax1.set_ylabel('Readout Fidelity $F_{RO}$', color=color1)
    line1 = ax1.plot(spacings_mhz, readout_fidelities, 'o-', color=color1, label='Readout Fidelity')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_ylim([-0.05, 1.05])

    ax2 = ax1.twinx()
    color2 = '#8c564b'
    ax2.set_ylabel(r'Logical Error Rate $P_L$', color=color2)
    line2 = ax2.plot(spacings_mhz, logical_error_rates, 'd--', color=color2, label=r'Logical Error Rate $P_L$')
    if ci_rates is not None:
        lows = [c[0] for c in ci_rates]
        highs = [c[1] for c in ci_rates]
        ax2.fill_between(spacings_mhz, lows, highs, color=color2, alpha=0.15)

    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim([-0.05, 1.05])

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right', framealpha=0.9)

    plt.title(f'Performance vs Frequency Spacing $\\Delta f$ (Linewidth $\\kappa = {linewidth_mhz:.1f}$ MHz)')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_joint_noise_crosstalk_heatmap(
    noise_grid: List[float],
    crosstalk_grid: List[float],
    pl_matrix: np.ndarray,
    save_path: str = "results/figures/joint_noise_crosstalk_heatmap.png",
):
    """
    Plot 2D Phase-Space Heatmap of Logical Error Rate P_L(sigma, c_0) with contour lines.
    """
    set_plot_style()
    fig, ax = plt.subplots(figsize=(8.5, 6.5))

    c_mesh, n_mesh = np.meshgrid(np.array(crosstalk_grid) * 100.0, np.array(noise_grid))
    
    # Heatmap
    cax = ax.pcolormesh(c_mesh, n_mesh, pl_matrix, cmap='viridis', shading='auto', vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r'Logical Error Rate $P_L$', rotation=270, labelpad=15)

    # Contour lines
    contours = ax.contour(c_mesh, n_mesh, pl_matrix, levels=[0.05, 0.15, 0.30, 0.50, 0.70], colors='white', linewidths=1.2)
    ax.clabel(contours, inline=True, fontsize=8, fmt='%.2f')

    ax.set_title(r'Joint Readout Phase Space: $P_L(\sigma, c_0)$ Heatmap & Contours')
    ax.set_xlabel('Crosstalk Coupling Amplitude $c_0$ (%)')
    ax.set_ylabel(r'AWGN Readout Noise Standard Deviation $\sigma$')

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_soft_vs_hard_comparison(
    noise_stds: List[float],
    pl_hard: List[float],
    ci_hard: List[Tuple[float, float]],
    pl_soft: List[float],
    ci_soft: List[Tuple[float, float]],
    save_path: str = "results/figures/soft_vs_hard_comparison.png",
):
    """Plot direct comparison between Hard-Decision and Soft-MAP decoding."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(7.5, 5.0))

    # Hard decision
    ax.plot(noise_stds, pl_hard, 's--', color='#d62728', label='Hard-Decision LUT Decoder')
    ax.fill_between(noise_stds, [c[0] for c in ci_hard], [c[1] for c in ci_hard], color='#d62728', alpha=0.15)

    # Soft decision
    ax.plot(noise_stds, pl_soft, 'o-', color='#2ca02c', label='Soft-MAP Likelihood Decoder')
    ax.fill_between(noise_stds, [c[0] for c in ci_soft], [c[1] for c in ci_soft], color='#2ca02c', alpha=0.15)

    ax.set_title(r'Decoding Comparison: Hard-Decision vs Soft-MAP ($P_L \pm 95\%$ Wilson CI)')
    ax.set_xlabel(r'Readout Noise Standard Deviation $\sigma$')
    ax.set_ylabel(r'Logical Error Rate $P_L$')
    ax.set_ylim([-0.02, 1.02])
    ax.legend(loc='lower right', framealpha=0.9)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
