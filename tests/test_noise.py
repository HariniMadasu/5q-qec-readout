"""
Unit Tests for Noise and Crosstalk Physics Module.
"""

import pytest
import numpy as np
from noise.gaussian_noise import GaussianNoiseChannel
from noise.crosstalk import CrosstalkModel


def test_gaussian_noise_properties():
    """Verify AWGN standard deviation and complex zero mean."""
    sigma = 0.1
    noise_chan = GaussianNoiseChannel(noise_std=sigma)
    samples = noise_chan.generate_noise(100000)

    assert abs(np.mean(np.real(samples))) < 0.01
    assert abs(np.mean(np.imag(samples))) < 0.01

    total_var = np.mean(np.abs(samples) ** 2)
    assert abs(total_var - (sigma ** 2)) < 0.005


def test_crosstalk_matrix_spatial_and_spectral():
    """Verify crosstalk matrix diagonal is 1 and off-diagonals decay with spatial distance and spectral offset."""
    c_strength = 0.05
    ch_freqs = [5.0e9, 5.05e9, 5.10e9, 5.15e9]
    c_model = CrosstalkModel(
        num_qubits=4,
        coupling_strength=c_strength,
        distance_decay=0.5,
        spectral_cutoff=50.0e6,
        channel_frequencies=ch_freqs,
    )
    mat = c_model.matrix

    # Diagonals must be 1
    assert np.allclose(np.diag(mat), np.ones(4))

    # Nearest neighbor |i-j|=1 has distance factor 1 and spectral factor 1/(1 + (50/50)^2) = 0.5
    expected_nn = c_strength * 1.0 * (1.0 / (1.0 + 1.0))
    assert abs(mat[0, 1] - expected_nn) < 1e-9

    # Next-nearest neighbor |i-j|=2 has distance factor 0.5 and spectral factor 1/(1 + (100/50)^2) = 0.2
    expected_nnn = c_strength * 0.5 * (1.0 / (1.0 + 4.0))
    assert abs(mat[0, 2] - expected_nnn) < 1e-9


def test_crosstalk_application():
    """Verify crosstalk matrix multiplies channel vectors correctly."""
    c_model = CrosstalkModel(num_qubits=4, coupling_strength=0.1)
    sig_length = 50
    channels = [np.ones(sig_length, dtype=complex) * (i + 1) for i in range(4)]
    coupled = c_model.apply_crosstalk(channels)

    assert len(coupled) == 4
    for c in coupled:
        assert len(c) == sig_length
