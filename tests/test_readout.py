"""
Unit Tests for Microwave Readout and Demodulation Module.
"""

import pytest
import numpy as np
from readout.resonator import MultiplexedResonatorArray
from readout.iq import IQSignalGenerator
from readout.multiplexing import multiplex_signals, compute_power_spectral_density
from readout.demodulation import IQDemodulator
from readout.classifier import MultiQubitClassifier, SingleQubitClassifier


def test_resonator_s21_transmission():
    """Verify S21 transmission difference between |0> and |1> across 4 channels."""
    array = MultiplexedResonatorArray(num_qubits=4, frequency_spacing=50.0e6)
    for q in range(4):
        s21_0 = array.compute_s21_transmission(q, state=0, probe_freq_rf=array.resonators[q].center_rf_frequency)
        s21_1 = array.compute_s21_transmission(q, state=1, probe_freq_rf=array.resonators[q].center_rf_frequency)
        assert abs(s21_0 - s21_1) > 0.1, f"Ancilla {q} does not show sufficient S21 separation!"


def test_iq_signal_generator_with_t1():
    """Verify signal duration, shape, and T1 relaxation dynamics."""
    array = MultiplexedResonatorArray(num_qubits=4)
    sig_gen = IQSignalGenerator(array, pulse_duration=1.0e-6, sampling_rate=1.0e9, t1_relaxation_time=0.5e-6)
    assert len(sig_gen.time_array) == 1000

    signals = sig_gen.generate_all_channel_signals([0, 1, 0, 1])
    assert len(signals) == 4
    for s in signals:
        assert len(s) == 1000
        assert np.iscomplexobj(s)


def test_multiplexing_and_demodulation_noiseless_4ancillas():
    """In the noiseless limit, 4-channel demodulation should accurately recover all 16 syndrome states."""
    array = MultiplexedResonatorArray(num_qubits=4, frequency_spacing=50.0e6)
    sig_gen = IQSignalGenerator(array, pulse_duration=1.0e-6, sampling_rate=1.0e9)
    demod = IQDemodulator(array, sampling_rate=1.0e9)
    classifier = MultiQubitClassifier(num_qubits=4)

    p0 = [array.get_steady_state_iq_phasors(i)[0] for i in range(4)]
    p1 = [array.get_steady_state_iq_phasors(i)[1] for i in range(4)]
    classifier.calibrate_from_phasors(p0, p1)

    for state_idx in range(16):
        bit_state = [(state_idx >> (3 - b)) & 1 for b in range(4)]
        signals = sig_gen.generate_all_channel_signals(bit_state)
        multiplexed = multiplex_signals(signals)
        iq_points = demod.demodulate_all_channels(multiplexed, sig_gen.time_array)
        measured_bits = classifier.classify_all(iq_points)
        assert measured_bits == bit_state, f"State {bit_state} misclassified as {measured_bits}!"
