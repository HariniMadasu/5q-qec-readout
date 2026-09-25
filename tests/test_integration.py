"""
Integration Tests for End-to-End QEC + 4-Ancilla Readout System.
"""

import pytest
import numpy as np
from readout.pipeline import ReadoutQECPipeline
from qec.encoder import get_logical_zero_statevector, get_plus_logical_statevector


def test_pipeline_low_noise_zero_error_hard_and_soft():
    """In the low noise and moderate frequency spacing regime, QEC recovery rate should be near 100%."""
    pipeline = ReadoutQECPipeline(
        num_channels=4,
        noise_std=0.05,
        crosstalk_strength=0.005,
        frequency_spacing=50.0e6,
    )
    
    num_shots = 50
    successes_hard = 0
    successes_soft = 0
    for _ in range(num_shots):
        res_h = pipeline.run_single_qec_shot(decoder_mode="hard")
        if res_h.is_logically_correct:
            successes_hard += 1
            
        res_s = pipeline.run_single_qec_shot(decoder_mode="soft")
        if res_s.is_logically_correct:
            successes_soft += 1
            
    assert successes_hard / num_shots >= 0.98, "Low noise Hard QEC success rate below 98%!"
    assert successes_soft / num_shots >= 0.98, "Low noise Soft QEC success rate below 98%!"


def test_pipeline_noise_degradation():
    """Higher readout noise should strictly reduce syndrome accuracy and increase logical error rate."""
    pipeline_low = ReadoutQECPipeline(num_channels=4, noise_std=0.05, crosstalk_strength=0.0)
    pipeline_high = ReadoutQECPipeline(num_channels=4, noise_std=4.5, crosstalk_strength=0.0)

    shots = 100
    syn_correct_low = sum(1 for _ in range(shots) if pipeline_low.run_single_qec_shot().syndrome_matches)
    syn_correct_high = sum(1 for _ in range(shots) if pipeline_high.run_single_qec_shot().syndrome_matches)

    assert syn_correct_low > syn_correct_high, (
        f"Expected syn_correct_low ({syn_correct_low}) > syn_correct_high ({syn_correct_high})"
    )
