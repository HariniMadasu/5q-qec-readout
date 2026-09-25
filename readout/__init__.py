"""
Frequency-Multiplexed Readout and Microwave Signal Processing Package.
"""

from readout.resonator import ResonatorConfig, MultiplexedResonatorArray
from readout.iq import IQSignalGenerator
from readout.multiplexing import multiplex_signals, compute_power_spectral_density
from readout.demodulation import IQDemodulator
from readout.classifier import SingleQubitClassifier, MultiQubitClassifier
from readout.pipeline import ReadoutQECPipeline, SimulationResult

__all__ = [
    "ResonatorConfig",
    "MultiplexedResonatorArray",
    "IQSignalGenerator",
    "multiplex_signals",
    "compute_power_spectral_density",
    "IQDemodulator",
    "SingleQubitClassifier",
    "MultiQubitClassifier",
    "ReadoutQECPipeline",
    "SimulationResult",
]
