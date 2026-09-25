"""
Additive White Gaussian Noise (AWGN) Channel Model.

Models cryogenic HEMT amplifier noise, thermal noise, and measurement chain fluctuation:
    S_noisy(t) = S(t) + N_I(t) + j * N_Q(t)
where N_I, N_Q ~ Normal(0, sigma^2 / 2), satisfying E[|N(t)|^2] = sigma^2.
"""

import numpy as np
from typing import Optional, Tuple


class GaussianNoiseChannel:
    """
    Simulates complex additive white Gaussian noise (AWGN) on continuous/discrete signals.
    """

    def __init__(self, noise_std: float = 0.05, rng: Optional[np.random.Generator] = None):
        """
        Args:
            noise_std: standard deviation sigma of total complex noise (sqrt(Var(I) + Var(Q))).
            rng: NumPy random generator instance.
        """
        self.noise_std = noise_std
        self.rng = rng if rng is not None else np.random.default_rng()

    def set_noise_std(self, noise_std: float):
        """Update noise standard deviation."""
        self.noise_std = noise_std

    def set_snr_db(self, signal: np.ndarray, snr_db: float):
        """
        Set noise standard deviation to achieve a specified SNR (in dB) for the given signal.
        """
        p_sig = np.mean(np.abs(signal) ** 2)
        snr_linear = 10.0 ** (snr_db / 10.0)
        p_noise = p_sig / max(snr_linear, 1e-12)
        self.noise_std = np.sqrt(p_noise)

    def generate_noise(self, length: int) -> np.ndarray:
        """
        Generate complex AWGN array of given length.
        """
        if self.noise_std <= 0:
            return np.zeros(length, dtype=complex)
            
        std_per_axis = self.noise_std / np.sqrt(2.0)
        n_i = self.rng.normal(0.0, std_per_axis, size=length)
        n_q = self.rng.normal(0.0, std_per_axis, size=length)
        return n_i + 1j * n_q

    def apply_noise(self, signal: np.ndarray) -> np.ndarray:
        """
        Add complex Gaussian noise to input signal.
        """
        noise = self.generate_noise(len(signal))
        return signal + noise
