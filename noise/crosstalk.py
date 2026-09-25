"""
Spatial and Spectral Crosstalk Modeling Module.

Models capacitive and inductive cross-coupling between frequency-multiplexed readout channels:
    S_coupled(t) = C @ S_channels(t)

where C is an N x N normalized crosstalk matrix:
- Diagonal: C_ii = 1.0 (intended channel signal)
- Off-diagonal: C_ij = c_0 * (d^(|i-j| - 1)) * g(|f_i - f_j|) for i != j
  where:
    - c_0 is the nearest-neighbor crosstalk coupling amplitude,
    - d is the spatial decay factor (0 < d <= 1),
    - g(Delta_f) = 1 / [1 + (Delta_f / f_c)^2] models frequency-dependent Lorentzian spectral roll-off.
"""

import numpy as np
from typing import List, Optional


class CrosstalkModel:
    """
    Simulates cross-coupling between multiple readout channels with independent
    spatial decay and frequency-dependent spectral overlap terms.
    """

    def __init__(
        self,
        num_qubits: int = 4,
        coupling_strength: float = 0.02,        # c_0 nearest-neighbor coupling amplitude
        distance_decay: float = 0.5,             # d spatial decay factor
        spectral_cutoff: float = 10.0e6,         # f_c spectral roll-off frequency in Hz
        channel_frequencies: Optional[List[float]] = None,
        custom_matrix: Optional[np.ndarray] = None,
    ):
        self.num_qubits = num_qubits
        self.coupling_strength = coupling_strength
        self.distance_decay = distance_decay
        self.spectral_cutoff = spectral_cutoff
        self.channel_frequencies = channel_frequencies

        if custom_matrix is not None:
            self.matrix = np.array(custom_matrix, dtype=float)
        else:
            self.matrix = self._build_crosstalk_matrix()

    def _build_crosstalk_matrix(self) -> np.ndarray:
        """
        Construct the crosstalk matrix:
        C_ij = c_0 * d^(|i-j| - 1) * (1 / (1 + (|f_i - f_j| / f_c)^2)) for i != j.
        """
        c = np.eye(self.num_qubits, dtype=float)
        if self.coupling_strength <= 0:
            return c

        for i in range(self.num_qubits):
            for j in range(self.num_qubits):
                if i != j:
                    dist = abs(i - j)
                    # Spatial decay term: c_0 * d^(dist - 1)
                    spatial_term = self.coupling_strength * (self.distance_decay ** (dist - 1))
                    
                    # Spectral overlap term
                    if self.channel_frequencies is not None and len(self.channel_frequencies) == self.num_qubits:
                        delta_f = abs(self.channel_frequencies[i] - self.channel_frequencies[j])
                        spectral_term = 1.0 / (1.0 + (delta_f / max(self.spectral_cutoff, 1e3)) ** 2)
                    else:
                        spectral_term = 1.0
                        
                    c[i, j] = spatial_term * spectral_term
        return c

    def set_coupling_strength(self, coupling_strength: float):
        """Update crosstalk coupling strength c_0 and rebuild matrix."""
        self.coupling_strength = coupling_strength
        self.matrix = self._build_crosstalk_matrix()

    def update_frequencies(self, channel_frequencies: List[float]):
        """Update channel frequencies for spectral coupling calculation."""
        self.channel_frequencies = channel_frequencies
        self.matrix = self._build_crosstalk_matrix()

    def apply_crosstalk(self, channel_signals: List[np.ndarray]) -> List[np.ndarray]:
        """
        Apply crosstalk matrix to channel signals before multiplexing:
        s_coupled_i(t) = sum_j C_ij * s_j(t)
        
        Args:
            channel_signals: List of 1D complex arrays.
            
        Returns:
            List of 1D complex arrays with crosstalk applied.
        """
        if len(channel_signals) != self.num_qubits:
            raise ValueError(f"Expected {self.num_qubits} signals, got {len(channel_signals)}")
            
        signal_matrix = np.array(channel_signals)
        coupled_matrix = self.matrix @ signal_matrix
        return [coupled_matrix[i] for i in range(self.num_qubits)]
