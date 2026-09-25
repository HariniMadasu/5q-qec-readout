"""
Frequency-Division Multiplexing (FDM) Module.

Combines multiple baseband resonator signals into a single multi-tone microwave line signal:
    S(t) = sum_{i=1}^5 s_i(t)
"""

import numpy as np
from typing import List, Tuple


def multiplex_signals(channel_signals: List[np.ndarray]) -> np.ndarray:
    """
    Sum multiple channel signals into a single composite frequency-multiplexed waveform.
    
    Args:
        channel_signals: List of 1D complex numpy arrays of identical length.
        
    Returns:
        1D complex numpy array representing the multiplexed feedline signal S(t).
    """
    if not channel_signals:
        raise ValueError("channel_signals list cannot be empty.")
    
    # Verify all arrays have matching shapes
    length = len(channel_signals[0])
    for s in channel_signals:
        if len(s) != length:
            raise ValueError("All channel signals must have the same length.")
            
    composite = np.zeros(length, dtype=complex)
    for s in channel_signals:
        composite += s
        
    return composite


def compute_power_spectral_density(
    signal: np.ndarray,
    sampling_rate: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the two-sided Power Spectral Density (PSD) using FFT.
    
    Returns:
        (frequencies_hz, psd_db)
    """
    n = len(signal)
    fft_vals = np.fft.fftshift(np.fft.fft(signal))
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / sampling_rate))
    
    # Power in dB: 10 * log10(|FFT|^2 / N)
    power = np.abs(fft_vals) ** 2 / n
    power_db = 10.0 * np.log10(np.maximum(power, 1e-18))
    return freqs, power_db
