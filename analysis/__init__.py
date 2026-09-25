"""
Analysis, Metrics, and Plotting Package.
"""

from analysis.metrics import (
    calculate_wilson_confidence_interval,
    calculate_state_fidelity,
    calculate_logical_error_rate,
    calculate_syndrome_accuracy,
    calculate_syndrome_hamming_distribution,
    calculate_per_ancilla_fidelities,
)
from analysis.plots import (
    plot_iq_clusters,
    plot_multiplexed_waveform_and_spectrum,
    plot_assignment_matrix,
    plot_syndrome_confusion_matrix,
    plot_noise_sweep,
    plot_crosstalk_sweep,
    plot_frequency_spacing_sweep,
    plot_joint_noise_crosstalk_heatmap,
    plot_soft_vs_hard_comparison,
)

__all__ = [
    "calculate_wilson_confidence_interval",
    "calculate_state_fidelity",
    "calculate_logical_error_rate",
    "calculate_syndrome_accuracy",
    "calculate_syndrome_hamming_distribution",
    "calculate_per_ancilla_fidelities",
    "plot_iq_clusters",
    "plot_multiplexed_waveform_and_spectrum",
    "plot_assignment_matrix",
    "plot_syndrome_confusion_matrix",
    "plot_noise_sweep",
    "plot_crosstalk_sweep",
    "plot_frequency_spacing_sweep",
    "plot_joint_noise_crosstalk_heatmap",
    "plot_soft_vs_hard_comparison",
]
