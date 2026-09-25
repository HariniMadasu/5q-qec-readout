"""
Complex Baseband IQ Waveform Generation and Time-Resolved Physics Dynamics.

Generates time-domain IQ waveforms for each readout resonator channel, modeling:
1. Cavity ring-up dynamics: (1 - exp(-kappa/2 * t))
2. State-dependent steady-state transmission phasors: S_21(|0>) vs S_21(|1>)
3. Time-resolved stochastic T_1 relaxation during measurement:
   - For qubits/ancillas in |1>, sample continuous decay time t_d ~ Exponential(1 / T_1).
   - Before t_d: cavity responds with |1> phasor.
   - After t_d: cavity field transitions exponentially towards |0> phasor with decay rate kappa / 2.
4. Baseband modulation carrier: exp(j * 2pi * f_bb * t)
"""

import numpy as np
from typing import List, Tuple, Optional
from readout.resonator import MultiplexedResonatorArray


class IQSignalGenerator:
    """
    Generates time-domain complex baseband IQ signals with realistic cavity dynamics
    and stochastic time-resolved T_1 qubit relaxation.
    """

    def __init__(
        self,
        resonator_array: MultiplexedResonatorArray,
        pulse_duration: float = 1.0e-6,     # 1 microsecond measurement pulse
        sampling_rate: float = 1.0e9,       # 1 GS/s sampling rate
        ringup_enabled: bool = True,         # Model cavity exponential ring-up
        t1_relaxation_time: Optional[float] = None,  # T_1 in seconds (e.g. 30e-6 for 30 us). None = infinite T1
        rng: Optional[np.random.Generator] = None,
    ):
        self.array = resonator_array
        self.pulse_duration = pulse_duration
        self.sampling_rate = sampling_rate
        self.ringup_enabled = ringup_enabled
        self.t1 = t1_relaxation_time
        self.rng = rng if rng is not None else np.random.default_rng()

        # Precompute time grid
        self.num_samples = int(np.round(self.pulse_duration * self.sampling_rate))
        self.time_array = np.linspace(0, self.pulse_duration, self.num_samples, endpoint=False)

    def set_t1(self, t1: Optional[float]):
        """Set or update T1 relaxation time in seconds."""
        self.t1 = t1

    def generate_single_channel_signal(
        self,
        qubit_index: int,
        qubit_state: int,
    ) -> np.ndarray:
        """
        Generate the complex time-domain waveform s_i(t) for a single channel.
        
        Args:
            qubit_index: 0 to num_qubits - 1
            qubit_state: 0 or 1
            
        Returns:
            complex 1D numpy array of length num_samples representing s_i(t).
        """
        cfg = self.array.resonators[qubit_index]
        phasor_0, phasor_1 = self.array.get_steady_state_iq_phasors(qubit_index)
        
        # Baseband modulation carrier exp(j * 2pi * f_bb * t)
        f_bb = cfg.baseband_frequency
        carrier = np.exp(1j * 2.0 * np.pi * f_bb * self.time_array)

        # Cavity ring-up envelope: (1 - exp(-kappa_angular * t))
        decay_rate = cfg.linewidth * np.pi  # kappa/2 in rad/s
        if self.ringup_enabled:
            envelope = 1.0 - np.exp(-decay_rate * self.time_array)
        else:
            envelope = np.ones_like(self.time_array)

        # State phasor profile across time t
        if qubit_state == 0:
            # Ground state |0> does not undergo T1 relaxation
            phasor_t = np.full_like(self.time_array, phasor_0, dtype=complex)
        else:
            # Excited state |1>: sample stochastic T1 decay time t_d ~ Exponential(1/T1)
            if self.t1 is not None and self.t1 > 0:
                t_decay = self.rng.exponential(scale=self.t1)
            else:
                t_decay = np.inf

            if t_decay >= self.pulse_duration:
                # No decay during measurement window
                phasor_t = np.full_like(self.time_array, phasor_1, dtype=complex)
            else:
                # Decay occurs at t_decay: cavity transitions from phasor_1 towards phasor_0
                phasor_t = np.empty_like(self.time_array, dtype=complex)
                mask_before = (self.time_array < t_decay)
                mask_after = ~mask_before

                phasor_t[mask_before] = phasor_1
                # Smooth exponential cavity mode relaxation towards phasor_0 after decay
                dt_after = self.time_array[mask_after] - t_decay
                phasor_t[mask_after] = phasor_0 + (phasor_1 - phasor_0) * np.exp(-decay_rate * dt_after)

        signal = phasor_t * envelope * carrier
        return signal

    def generate_all_channel_signals(
        self,
        qubit_states: List[int],
    ) -> List[np.ndarray]:
        """
        Generate separate time-domain waveforms for all channels.
        
        Args:
            qubit_states: list of binary states (e.g. 4 ancilla states [s1, s2, s3, s4])
            
        Returns:
            List of complex 1D arrays [s0(t), s1(t), ...].
        """
        if len(qubit_states) != self.array.num_qubits:
            raise ValueError(f"Expected {self.array.num_qubits} states, got {len(qubit_states)}")

        return [
            self.generate_single_channel_signal(i, qubit_states[i])
            for i in range(self.array.num_qubits)
        ]
