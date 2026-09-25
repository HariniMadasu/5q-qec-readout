"""
End-to-End Frequency-Multiplexed Ancilla Readout & QEC Integration Pipeline.

Connects:
Logical State -> Quantum Error -> 9-Qubit Ancilla Stabilizer Circuit ->
4 Ancilla States (s1, s2, s3, s4) -> 4 Multiplexed Microwave Resonators ->
Crosstalk Matrix (Spatial & Spectral) -> AWGN Noise -> Digital IQ Demodulation ->
Hard-Decision Classification or Soft-MAP Decoding -> Pauli Correction ->
Logical Fidelity & Logical Error Rate (P_L).
"""

import numpy as np
from typing import List, Tuple, Dict, Optional, Any
from dataclasses import dataclass

from qec.stabilizers import STABILIZERS
from qec.encoder import get_logical_zero_statevector, get_arbitrary_logical_statevector
from qec.errors import ALL_SINGLE_QUBIT_ERRORS, apply_error_to_statevector
from qec.syndrome import extract_syndrome_projective, measure_syndrome_with_ancillas_9q
from qec.decoder import (
    LookupTableDecoder,
    SoftMAPDecoder,
    compute_state_fidelity,
    is_logical_state_valid,
)

from readout.resonator import MultiplexedResonatorArray
from readout.iq import IQSignalGenerator
from readout.multiplexing import multiplex_signals
from readout.demodulation import IQDemodulator
from readout.classifier import MultiQubitClassifier
from noise.gaussian_noise import GaussianNoiseChannel
from noise.crosstalk import CrosstalkModel


@dataclass
class SimulationResult:
    """Stores result of a single QEC + Readout shot."""
    true_error: Tuple[str, int]
    true_syndrome: Tuple[int, int, int, int]
    measured_syndrome: Tuple[int, int, int, int]
    decoded_error: Tuple[str, int]
    logical_fidelity: float
    is_logically_correct: bool
    syndrome_matches: bool
    iq_points: List[Tuple[float, float]]
    decoder_mode: str
    soft_posteriors: Optional[np.ndarray] = None


class ReadoutQECPipeline:
    """
    Unified end-to-end pipeline simulating the physical 4-channel microwave readout chain
    measuring syndrome ancillas coupled to the [[5,1,3]] stabilizer code.
    """

    def __init__(
        self,
        num_channels: int = 4,
        base_center_freq: float = 5.0e9,
        frequency_spacing: float = 50.0e6,
        linewidth: float = 2.0e6,
        dispersive_shift: float = 1.0e6,
        noise_std: float = 0.05,
        crosstalk_strength: float = 0.02,
        crosstalk_distance_decay: float = 0.5,
        pulse_duration: float = 1.0e-6,
        sampling_rate: float = 1.0e9,
        t1_relaxation_time: Optional[float] = None,
        use_ancilla_circuit: bool = True,
        rng: Optional[np.random.Generator] = None,
    ):
        self.num_channels = num_channels
        self.use_ancilla_circuit = use_ancilla_circuit
        self.rng = rng if rng is not None else np.random.default_rng()

        # 1. Resonator Array (4 channels for S1, S2, S3, S4)
        self.array = MultiplexedResonatorArray(
            num_qubits=num_channels,
            base_center_freq=base_center_freq,
            frequency_spacing=frequency_spacing,
            linewidth=linewidth,
            dispersive_shift=dispersive_shift,
        )

        # 2. IQ Signal Generator with T1 dynamics
        self.signal_gen = IQSignalGenerator(
            resonator_array=self.array,
            pulse_duration=pulse_duration,
            sampling_rate=sampling_rate,
            ringup_enabled=True,
            t1_relaxation_time=t1_relaxation_time,
            rng=self.rng,
        )

        # 3. Demodulator
        self.demodulator = IQDemodulator(
            resonator_array=self.array,
            sampling_rate=sampling_rate,
            use_lpf=True,
        )

        # 4. Noise and Crosstalk
        self.noise_channel = GaussianNoiseChannel(noise_std=noise_std, rng=self.rng)
        ch_freqs = self.array.get_all_baseband_frequencies()
        self.crosstalk_model = CrosstalkModel(
            num_qubits=num_channels,
            coupling_strength=crosstalk_strength,
            distance_decay=crosstalk_distance_decay,
            spectral_cutoff=linewidth * 2.0,
            channel_frequencies=ch_freqs,
        )

        # 5. Classifiers and Decoders
        self.classifier = MultiQubitClassifier(num_qubits=num_channels)
        self.hard_decoder = LookupTableDecoder(calibrate_dynamically=True)
        self.soft_decoder = SoftMAPDecoder()

        # Calibrate classifier and soft decoder on current physical model
        self.calibrate_receivers(num_calibration_shots=100)

    def calibrate_receivers(self, num_calibration_shots: int = 100):
        """
        Calibrate 2D discrimination thresholds and Gaussian MAP parameters
        by acquiring noisy IQ clusters for ground (|0>) and excited (|1>) states.
        """
        cal_0: List[List[Tuple[float, float]]] = [[] for _ in range(self.num_channels)]
        cal_1: List[List[Tuple[float, float]]] = [[] for _ in range(self.num_channels)]

        shots_per_channel = max(10, num_calibration_shots // self.num_channels)
        for q in range(self.num_channels):
            # Ground state |0> on ancilla q
            state_0 = [0] * self.num_channels
            for _ in range(shots_per_channel):
                signals_0 = self.signal_gen.generate_all_channel_signals(state_0)
                coupled_0 = self.crosstalk_model.apply_crosstalk(signals_0)
                composite_0 = multiplex_signals(coupled_0)
                noisy_0 = self.noise_channel.apply_noise(composite_0)
                iq_0 = self.demodulator.demodulate_all_channels(noisy_0, self.signal_gen.time_array)
                cal_0[q].append(iq_0[q])

            # Excited state |1> on ancilla q
            state_1 = [0] * self.num_channels
            state_1[q] = 1
            for _ in range(shots_per_channel):
                signals_1 = self.signal_gen.generate_all_channel_signals(state_1)
                coupled_1 = self.crosstalk_model.apply_crosstalk(signals_1)
                composite_1 = multiplex_signals(coupled_1)
                noisy_1 = self.noise_channel.apply_noise(composite_1)
                iq_1 = self.demodulator.demodulate_all_channels(noisy_1, self.signal_gen.time_array)
                cal_1[q].append(iq_1[q])

        self.classifier.calibrate_from_data(cal_0, cal_1)
        mu_0, mu_1, noise_vars = self.classifier.get_calibration_parameters()
        self.soft_decoder.set_calibration(mu_0, mu_1, noise_vars)
        self.calibration_data = (cal_0, cal_1)

    def read_ancillas_through_hardware(
        self,
        ancilla_states: List[int],
    ) -> Tuple[List[int], List[Tuple[float, float]], np.ndarray]:
        """
        Simulate the full physical 4-channel microwave readout chain for given ancilla states.
        
        Returns:
            (measured_bits, demodulated_iq_points, received_noisy_signal)
        """
        # 1. Resonator time-domain signal generation (with T1 decay & ringup)
        raw_signals = self.signal_gen.generate_all_channel_signals(ancilla_states)
        
        # 2. Spatial and spectral crosstalk
        coupled_signals = self.crosstalk_model.apply_crosstalk(raw_signals)
        
        # 3. Frequency-division multiplexing
        composite_feedline_signal = multiplex_signals(coupled_signals)
        
        # 4. Thermal / AWGN noise
        received_signal = self.noise_channel.apply_noise(composite_feedline_signal)
        
        # 5. DDC & matched filtering
        iq_points = self.demodulator.demodulate_all_channels(received_signal, self.signal_gen.time_array)
        
        # 6. Hard classification
        measured_bits = self.classifier.classify_all(iq_points)
        
        return measured_bits, iq_points, received_signal

    def run_single_qec_shot(
        self,
        initial_logical_state: Optional[np.ndarray] = None,
        pauli_error: Optional[Tuple[str, int]] = None,
        decoder_mode: str = "hard",
    ) -> SimulationResult:
        """
        Execute an end-to-end QEC cycle:
        1. Prepare logical codeword.
        2. Inject physical Pauli error.
        3. Extract syndrome via 9-qubit ancilla stabilizer circuit.
        4. Pass ancilla states through the 4-channel multiplexed noisy microwave readout.
        5. Decode using either 'hard' (LUT) or 'soft' (Soft-MAP) decoding.
        6. Apply correction to data state.
        7. Compute logical fidelity and success status.
        """
        if initial_logical_state is None:
            initial_logical_state = get_logical_zero_statevector()
            
        if pauli_error is None:
            idx = self.rng.integers(0, len(ALL_SINGLE_QUBIT_ERRORS))
            pauli_error = ALL_SINGLE_QUBIT_ERRORS[idx]

        p_type, q_idx = pauli_error

        # 1. Inject error
        corrupted_sv = apply_error_to_statevector(initial_logical_state, p_type, q_idx)

        # 2. Extract syndrome into ancillas
        if self.use_ancilla_circuit:
            true_syndrome, collapsed_data, _ = measure_syndrome_with_ancillas_9q(corrupted_sv, rng=self.rng)
        else:
            true_syndrome = extract_syndrome_projective(corrupted_sv)
            collapsed_data = corrupted_sv

        # 3. Read out the 4 syndrome ancillas via multiplexed microwave resonators
        ancilla_states = list(true_syndrome[:self.num_channels])
        measured_bits, iq_points, _ = self.read_ancillas_through_hardware(ancilla_states)
        measured_syndrome = tuple(measured_bits[:4])

        # 4. Decode & Correct
        soft_posteriors = None
        if decoder_mode == "soft":
            decoded_error, decoded_syndrome, soft_posteriors = self.soft_decoder.decode_soft(iq_points)
            p_rec, q_rec = decoded_error
            corrected_sv = apply_error_to_statevector(collapsed_data, p_rec, q_rec)
        else:
            corrected_sv, decoded_error = self.hard_decoder.correct_statevector(collapsed_data, measured_syndrome)

        # 5. Evaluate Logical Fidelity
        fidelity = compute_state_fidelity(initial_logical_state, corrected_sv)
        is_logically_correct = is_logical_state_valid(initial_logical_state, corrected_sv, fidelity_threshold=0.99)
        syndrome_matches = (true_syndrome == measured_syndrome)

        return SimulationResult(
            true_error=pauli_error,
            true_syndrome=true_syndrome,
            measured_syndrome=measured_syndrome,
            decoded_error=decoded_error,
            logical_fidelity=fidelity,
            is_logically_correct=is_logically_correct,
            syndrome_matches=syndrome_matches,
            iq_points=iq_points,
            decoder_mode=decoder_mode,
            soft_posteriors=soft_posteriors,
        )
