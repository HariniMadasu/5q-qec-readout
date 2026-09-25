"""
Digital IQ Demodulation and Matched Filtering Module.

Performs:
1. Digital Down-Conversion (DDC): Multiplies composite received signal by exp(-j * 2pi * f_bb_i * t).
2. Low-Pass Filtering (LPF): Attenuates out-of-band multiplexed channels and high-frequency mixing products.
3. Matched Filter Integration: Integrates filtered signal over readout window to yield single IQ point (I_i, Q_i).
"""

import numpy as np
from scipy import signal as sp_signal
from typing import List, Tuple, Optional
from readout.resonator import MultiplexedResonatorArray


class IQDemodulator:
    """
    Demodulates a composite multi-tone received signal into distinct (I, Q) measurements
    for each readout channel.
    """

    def __init__(
        self,
        resonator_array: MultiplexedResonatorArray,
        sampling_rate: float = 1.0e9,
        use_lpf: bool = True,
        filter_order: int = 4,
        cutoff_margin: float = 0.4,
    ):
        self.array = resonator_array
        self.sampling_rate = sampling_rate
        self.use_lpf = use_lpf
        self.filter_order = filter_order
        self.cutoff_margin = cutoff_margin

    def _get_lpf_sos(self, cutoff_freq: float) -> np.ndarray:
        """Design digital Butterworth low-pass filter in Second-Order Sections (SOS)."""
        nyquist = 0.5 * self.sampling_rate
        safe_cutoff = min(max(cutoff_freq, 1e5), nyquist * 0.95)
        normalized_cutoff = safe_cutoff / nyquist
        sos = sp_signal.butter(self.filter_order, normalized_cutoff, btype='lowpass', output='sos')
        return sos

    def demodulate_channel(
        self,
        received_signal: np.ndarray,
        qubit_index: int,
        time_array: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """
        Demodulate the composite signal for a specific readout channel.
        
        Args:
            received_signal: 1D complex array of received feedline voltage.
            qubit_index: 0 to num_qubits - 1.
            time_array: time grid in seconds. If None, derived from sampling_rate.
            
        Returns:
            (I, Q) tuple representing the demodulated complex phasor.
        """
        n = len(received_signal)
        if time_array is None:
            time_array = np.linspace(0, n / self.sampling_rate, n, endpoint=False)
            
        cfg = self.array.resonators[qubit_index]
        f_bb = cfg.baseband_frequency

        # 1. Digital Down-Conversion (mixing with local oscillator)
        lo_carrier = np.exp(-1j * 2.0 * np.pi * f_bb * time_array)
        mixed_signal = received_signal * lo_carrier

        # 2. Low-Pass Filtering
        if self.use_lpf:
            cutoff = max(self.cutoff_margin * self.array.frequency_spacing, cfg.linewidth * 3.0)
            sos = self._get_lpf_sos(cutoff)
            filtered_signal = sp_signal.sosfilt(sos, mixed_signal)
        else:
            filtered_signal = mixed_signal

        # 3. Matched Filter Integration
        integrated_iq = np.mean(filtered_signal)
        return float(np.real(integrated_iq)), float(np.imag(integrated_iq))

    def demodulate_all_channels(
        self,
        received_signal: np.ndarray,
        time_array: Optional[np.ndarray] = None,
    ) -> List[Tuple[float, float]]:
        """
        Demodulate all readout channels from a single composite waveform.
        
        Returns:
            List of (I_i, Q_i) tuples.
        """
        return [
            self.demodulate_channel(received_signal, i, time_array)
            for i in range(self.array.num_qubits)
        ]
