"""
Dispersive Jaynes-Cummings Readout Resonator Model for Superconducting Qubits.

Physics:
- 4 (or N) frequency-multiplexed superconducting readout resonators coupled to a common feedline.
- Resonator frequency: f_i (or baseband offset f_bb_i = (i - (N-1)/2) * Delta_f).
- Qubit-state dependent dispersive frequency shift:
    f_res(0) = f_i - chi_i
    f_res(1) = f_i + chi_i
- Complex transmission coefficient S_21:
    S_21(f, state) = 1 - (kappa_ext / (kappa/2 + 1j * 2*pi*(f - f_res(state))))
- Baseband phasor response:
    A_state * exp(1j * phi_state)
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class ResonatorConfig:
    """Configuration parameters for a single readout resonator channel."""
    qubit_index: int
    baseband_frequency: float       # Hz, baseband tone frequency f_bb
    center_rf_frequency: float      # Hz, e.g. 5.0 GHz
    linewidth: float = 2.0e6        # Hz, total cavity decay rate kappa / 2pi (e.g. 2 MHz)
    coupling_rate: float = 1.0e6    # Hz, external coupling kappa_ext / 2pi (e.g. 1 MHz)
    dispersive_shift: float = 1.0e6 # Hz, chi / 2pi (e.g. 1 MHz)
    probe_amplitude: float = 1.0     # Relative drive amplitude
    phase_offset: float = 0.0        # Radians, hardware line phase offset


class MultiplexedResonatorArray:
    """
    Array of frequency-multiplexed readout resonators coupled to a single feedline.
    Defaulted to 4 channels for syndrome ancilla readout (S1, S2, S3, S4).
    """

    def __init__(
        self,
        num_qubits: int = 4,
        base_center_freq: float = 5.0e9,        # 5 GHz center
        frequency_spacing: float = 50.0e6,      # 50 MHz Delta_f
        linewidth: float = 2.0e6,               # 2 MHz kappa / 2pi
        dispersive_shift: float = 1.0e6,        # 1 MHz chi / 2pi
        coupling_rate: Optional[float] = None,
        probe_amplitude: float = 1.0,
    ):
        self.num_qubits = num_qubits
        self.base_center_freq = base_center_freq
        self.frequency_spacing = frequency_spacing
        self.linewidth = linewidth
        self.dispersive_shift = dispersive_shift
        self.coupling_rate = coupling_rate if coupling_rate is not None else linewidth / 2.0
        self.probe_amplitude = probe_amplitude

        self.resonators: List[ResonatorConfig] = []
        self._initialize_resonators()

    def _initialize_resonators(self):
        """Configure resonator parameters for all channels centered symmetrically."""
        self.resonators.clear()
        mid = (self.num_qubits - 1) / 2.0
        for i in range(self.num_qubits):
            offset_idx = i - mid
            f_bb = offset_idx * self.frequency_spacing
            f_rf = self.base_center_freq + f_bb
            
            cfg = ResonatorConfig(
                qubit_index=i,
                baseband_frequency=f_bb,
                center_rf_frequency=f_rf,
                linewidth=self.linewidth,
                coupling_rate=self.coupling_rate,
                dispersive_shift=self.dispersive_shift,
                probe_amplitude=self.probe_amplitude,
                phase_offset=0.0,
            )
            self.resonators.append(cfg)

    def update_frequency_spacing(self, new_spacing: float):
        """Update frequency spacing Delta_f and recompute baseband frequencies."""
        self.frequency_spacing = new_spacing
        self._initialize_resonators()

    def update_linewidth(self, new_linewidth: float):
        """Update cavity linewidth kappa."""
        self.linewidth = new_linewidth
        self.coupling_rate = new_linewidth / 2.0
        self._initialize_resonators()

    def compute_s21_transmission(self, qubit_index: int, state: int, probe_freq_rf: float) -> complex:
        """
        Compute steady-state complex transmission coefficient S_21 for a given qubit state.
        
        Args:
            qubit_index: 0 to num_qubits - 1
            state: 0 or 1
            probe_freq_rf: RF probe drive frequency in Hz
        """
        cfg = self.resonators[qubit_index]
        # Resonator frequency shifts by -chi for |0> and +chi for |1>
        sign = -1.0 if state == 0 else 1.0
        f_res = cfg.center_rf_frequency + sign * cfg.dispersive_shift

        delta_f = probe_freq_rf - f_res
        kappa = cfg.linewidth
        kappa_ext = cfg.coupling_rate

        # S_21 = 1 - (kappa_ext / (kappa/2 + 1j * 2pi * delta_f))
        s21 = 1.0 - (kappa_ext / ((kappa / 2.0) + 1j * 2.0 * np.pi * delta_f))
        return s21

    def get_steady_state_iq_phasors(self, qubit_index: int) -> Tuple[complex, complex]:
        """
        Compute the ideal baseband IQ transmission phasors for states |0> and |1>
        probed exactly at the bare center frequency f_0.
        
        Returns:
            (phasor_0, phasor_1) as complex numbers I + jQ.
        """
        cfg = self.resonators[qubit_index]
        s21_0 = self.compute_s21_transmission(qubit_index, state=0, probe_freq_rf=cfg.center_rf_frequency)
        s21_1 = self.compute_s21_transmission(qubit_index, state=1, probe_freq_rf=cfg.center_rf_frequency)
        
        phasor_0 = cfg.probe_amplitude * s21_0 * np.exp(1j * cfg.phase_offset)
        phasor_1 = cfg.probe_amplitude * s21_1 * np.exp(1j * cfg.phase_offset)
        return phasor_0, phasor_1

    def get_all_baseband_frequencies(self) -> List[float]:
        """Return list of baseband frequencies for all channels."""
        return [r.baseband_frequency for r in self.resonators]
