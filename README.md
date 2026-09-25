# Cross-Layer Five-Qubit QEC with Multiplexed Dispersive Readout

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python Version" />
  <img src="https://img.shields.io/badge/Qiskit-1.0%2B-6929C4?logo=qiskit&logoColor=white" alt="Qiskit Version" />
  <img src="https://img.shields.io/badge/Tests-14%2F14%20Passing-brightgreen?logo=pytest&logoColor=white" alt="Pytest Status" />
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" />
  <img src="https://img.shields.io/badge/IEEE-Bangalore%20Section-00629B?logo=ieee&logoColor=white" alt="IEEE Bangalore Section" />
</p>

An end-to-end research simulation framework connecting the canonical **$[[5,1,3]]$ quantum error-correcting stabilizer code** directly to physical **frequency-division multiplexed (FDM) dispersive circuit-QED microwave readout hardware**.

Unlike conventional QEC studies that abstract syndrome measurements into idealized classical bit-flip channels, this framework models the full cross-layer physics: unitary nine-qubit syndrome extraction circuits, dispersive resonator cavity dynamics, time-resolved stochastic $T_1$ relaxation, cryogenic AWGN noise, spatial & Lorentzian spectral crosstalk, and both Hard-Decision and analog Soft-MAP decoders.

---

## 📑 Table of Contents

- [Key Highlights](#-key-highlights)
- [System Architecture](#️-system-architecture)
- [Mathematical Formulation](#-mathematical-formulation)
- [Repository Structure](#-repository-structure)
- [Installation & Quickstart](#-installation--quickstart)
- [Reproducing Experiments](#-reproducing-experiments)
- [Publication Figures & Visualizations](#-publication-figures--visualizations)
- [Automated Testing](#-automated-testing)
- [Manuscript & Presentation](#-manuscript--presentation)
- [Authors & Citation](#-authors--citation)
- [License](#-license)

---

## 🌟 Key Highlights

- **Full 9-Qubit Unitary Circuit**: Implements 5 data qubits and 4 syndrome ancillas measuring stabilizers $S_1 = XZZXI$, $S_2 = IXZZX$, $S_3 = XIXZZ$, $S_4 = ZXIXZ$. Verified against Pauli commutation algebra with 100% agreement.
- **Dispersive Microwave FDM Array**: Simulates 4 frequency-separated superconducting readout resonators coupled to a single feedline via complex transmission $S_{21}(\omega)$ and Jaynes-Cummings dispersive shifts $\pm\chi$.
- **Realistic Readout Impairments**:
  - Cavity ring-up and ring-down exponential dynamics.
  - Continuous stochastic $T_1$ relaxation ($t_d \sim \text{Exp}(1/T_1)$) distorting IQ trajectories during finite measurement integration windows.
  - Spatial distance decay and Lorentzian spectral overlap crosstalk matrix $C_{ij}$.
  - Cryogenic HEMT amplifier additive white Gaussian noise (AWGN).
- **Dual Decoding Paradigms**:
  - **Hard-Decision LUT**: Optimal 2D Fisher Linear Discriminant Analysis (LDA) thresholding $\to \hat{\mathbf{s}} \in \{0,1\}^4 \to$ Lookup Table error correction.
  - **Analog Soft-MAP Likelihood**: Direct inference over raw IQ centroids using 2D continuous Gaussian likelihoods: $\hat{E} = \arg\max_E [\log P(E) + \sum \log P(IQ_k \mid s_k(E))]$.
- **Rigorous Statistics**: All logical error rates $P_L$ evaluated with asymmetric **95% Wilson score confidence intervals**.

---

## 🏛️ System Architecture

```text
                                         PROJECT ARCHITECTURE
                                                  │
                 ┌────────────────────────────────┼────────────────────────────────┐
                 ↓                                ↓                                ↓
         [QEC Core Module]                [Readout Module]                  [Noise Module]
         - 5 Data Qubits                  - 4 Dispersive Resonators (chi)   - Cryogenic AWGN (sigma)
         - 4 Syndrome Ancillas            - FDM Line (Delta_f, kappa)       - Spatial & Spectral Crosstalk
         - Stabilizers (S1..S4)           - Time-Resolved T1 Dynamics       - Cavity Ring-Up / Ring-Down
         - 9-Qubit Unitary Circuit        - IQ Demodulation & Matched LPF
                 │                                │                                │
                 └────────────────────────────────┼────────────────────────────────┘
                                                  ↓
                                      [Integration Pipeline]
                       (Data Qubits -> 9Q Circuit -> 4 Ancillas -> 4 Resonators)
                                                  │
                                                  ↓
                                         [Receiver & Decoders]
                        ┌─────────────────────────┴─────────────────────────┐
                        ↓                                                   ↓
             [Hard-Decision Decoder]                             [Soft-MAP Likelihood Decoder]
             - 2D Fisher LDA Boundaries                          - Analog 2D Gaussian Likelihoods
             - Discrete Syndrome -> LUT                          - hat{E} = argmax [log P(E) + sum log P(IQ|s)]
                        └─────────────────────────┬─────────────────────────┘
                                                  ↓
                                       [Performance Analysis]
                       - Logical Error Rate P_L with 95% Wilson Confidence Intervals
                       - 16x16 Syndrome Assignment Matrix & Hamming Distance Distribution
                       - 2D Joint Phase-Space Heatmap P_L(sigma, c_0)
```

---

## 📐 Mathematical Formulation

### 1. Quantum Error Correction ($[[5,1,3]]$ Stabilizer Code)
The 5-qubit code encodes 1 logical qubit ($k=1$) into 5 physical data qubits ($n=5$) with code distance $d=3$, protecting against arbitrary single-qubit Pauli errors ($X, Y, Z$).

- **Stabilizer Generators**:
  $$\begin{aligned}
  S_1 &= X \otimes Z \otimes Z \otimes X \otimes I \\
  S_2 &= I \otimes X \otimes Z \otimes Z \otimes X \\
  S_3 &= X \otimes I \otimes X \otimes Z \otimes Z \\
  S_4 &= Z \otimes X \otimes I \otimes X \otimes Z
  \end{aligned}$$
- **Logical Operators**:
  $$X_L = X^{\otimes 5}, \quad Z_L = Z^{\otimes 5}, \quad Y_L = -Y^{\otimes 5}$$
- **Ancilla-Assisted Circuit**:
  4 ancillas initialized in $|0\rangle_a$ are entangled with the data register via controlled Pauli rotations $C(S_k)$, projecting data errors into an observable classical bitstring $\mathbf{s} = (s_1, s_2, s_3, s_4) \in \{0, 1\}^4$.

### 2. Dispersive Jaynes-Cummings Microwave Readout
- **State-Dependent Cavity Shift**:
  $$\omega_r(|0\rangle) = \omega_r - \chi, \quad \omega_r(|1\rangle) = \omega_r + \chi$$
- **Complex Feedline Transmission ($S_{21}$)**:
  $$S_{21}(\omega) = 1 - \frac{\kappa_{\text{ext}}}{\kappa/2 + j(\omega - \omega_r \mp \chi)}$$
- **Time-Resolved $T_1$ Relaxation**:
  For ancillas in state $|1\rangle$, continuous decay times are drawn from $t_d \sim \text{Exp}(1/T_1)$. The transient cavity response switches dynamically:
  $$IQ(t) = \begin{cases} IQ_1(t), & t < t_d \\ IQ_0(t), & t \ge t_d \end{cases}$$
- **Spatial & Spectral Crosstalk Coupling Matrix**:
  $$\vec{S}_{\text{coupled}}(t) = C \cdot \vec{S}(t), \quad C_{ii} = 1, \quad C_{ij} = c_0 \, d^{|i-j|-1} \frac{1}{1 + \left(\frac{|f_i - f_j|}{f_c}\right)^2} \quad (i \neq j)$$
  where $c_0$ is nearest-neighbor leakage, $d$ is spatial attenuation, and $f_c$ is the spectral roll-off cutoff.
- **Received Multi-Tone Signal**:
  $$S_{\text{rx}}(t) = \sum_{k=1}^4 s_{k,\text{coupled}}(t) + N(t), \quad N(t) \sim \mathcal{CN}(0, \sigma^2)$$

### 3. Decoders: Hard-Decision vs Soft-MAP
- **Hard-Decision LUT Decoder**: 2D IQ thresholding $\to \hat{\mathbf{s}} \in \{0, 1\}^4 \to$ Lookup Table $\to \hat{E}$.
- **Soft-MAP Likelihood Decoder**:
  $$\hat{E} = \arg\max_{E} \left[ \log P(E) + \sum_{k=1}^4 \log P(IQ_k \mid s_k(E)) \right]$$
  where $P(IQ_k \mid s_k(E)) \sim \mathcal{N}(\mu_{k, s_k}, \sigma_k^2)$ is the empirical 2D Gaussian conditional likelihood.

### 4. Statistical Rigor (95% Wilson Score Confidence Intervals)
For $k$ logical failures in $N$ Monte Carlo trials ($\hat{p} = k/N$), error bounds are calculated as:
$$\text{CI}_{95\%} = \frac{\hat{p} + \frac{z^2}{2N} \pm z \sqrt{\frac{\hat{p}(1-\hat{p})}{N} + \frac{z^2}{4N^2}}}{1 + \frac{z^2}{N}}, \quad z = 1.96$$

---

## 📂 Repository Structure

```text
.
├── main.py                             # Unified CLI entry point for all experiments
├── pyproject.toml                      # Package build configuration & metadata
├── requirements.txt                    # Python dependency requirements
├── README.md                           # Project documentation
├── LICENSE                             # MIT Open-Source License
├── main.tex                            # IEEE conference paper source (LaTeX)
├── main.pdf                            # Compiled IEEE conference paper
├── IEEEtran.cls                        # IEEE conference LaTeX class file
├── cite.sty                            # LaTeX citation style
├── xcolor.sty                          # LaTeX color style
├── qec_optimized_5min.pptx             # Conference presentation slide deck (5-min format)
├── conference_presentation_guide.md    # Conference & poster preparation guide
├── walkthrough.md                      # Technical architecture walkthrough
│
├── qec/                                # Quantum Error Correction core
│   ├── encoder.py                      # Logical codeword generators & statevectors
│   ├── stabilizers.py                  # Commutation algebra & theoretical lookup tables
│   ├── errors.py                       # Single-qubit Pauli error operators
│   ├── syndrome.py                     # Projective & 9-qubit unitary ancilla circuits
│   └── decoder.py                      # Hard-Decision LUT & Soft-MAP decoders
│
├── readout/                            # Microwave hardware & signal processing
│   ├── resonator.py                    # Dispersive Jaynes-Cummings S21 transmission
│   ├── iq.py                           # Baseband IQ signals with ring-up & T1 decay
│   ├── multiplexing.py                 # FDM feedline synthesis & channel separation
│   ├── demodulation.py                 # Digital down-conversion (DDC) & matched LPF
│   ├── classifier.py                   # 2D Fisher LDA thresholding & soft likelihoods
│   └── pipeline.py                     # Integrated cross-layer simulation pipeline
│
├── noise/                              # Physical noise models
│   ├── gaussian_noise.py               # Additive white Gaussian noise (AWGN)
│   └── crosstalk.py                    # Spatial & Lorentzian spectral crosstalk matrix
│
├── experiments/                        # Monte Carlo simulation protocols
│   ├── baseline.py                     # Ideal noiseless QEC verification
│   ├── circuit_verification.py         # Dedicated 16-case syndrome circuit verification
│   ├── noise_sweep.py                  # Readout AWGN noise vs P_L (Hard vs Soft)
│   ├── crosstalk_sweep.py              # Inter-resonator crosstalk vs P_L
│   ├── frequency_sweep.py              # Frequency channel spacing Delta_f vs P_L
│   └── joint_sweep.py                  # 2D Joint phase-space sweep P_L(sigma, c_0)
│
├── analysis/                           # Visualization and statistics
│   ├── metrics.py                      # Wilson score CIs, assignment & confusion matrices
│   └── plots.py                        # Publication-quality matplotlib figure generators
│
├── results/                            # Pre-generated experimental outputs
│   └── figures/                        # Publication figures (PNG, 300 DPI)
│
└── tests/                              # Automated pytest suite (14 unit & integration tests)
    ├── test_qec.py                     # Stabilizer & decoder tests
    ├── test_readout.py                 # S21, IQ dynamics, and multiplexing tests
    ├── test_noise.py                   # AWGN and crosstalk matrix tests
    └── test_integration.py             # End-to-end cross-layer pipeline tests
```

---

## 🚀 Installation & Quickstart

### 1. Prerequisites
- Python **3.10** or higher
- Git

### 2. Clone the Repository
```bash
git clone https://github.com/<your-username>/five-qubit-qec-readout.git
cd five-qubit-qec-readout
```

### 3. Create a Virtual Environment & Install
```bash
python3 -m venv venv
source venv/bin/activate

# Install dependencies in editable mode
pip install -e .

# Or install via requirements.txt
pip install -r requirements.txt
```

---

## 🔬 Reproducing Experiments

All experiments can be executed via the unified command-line interface in `main.py`:

```bash
# 1. Verify 16-case Pauli error syndrome extraction (Commutation vs Projective vs 9Q Circuit)
python3 main.py --experiment verification

# 2. Verify ideal baseline QEC recovery across logical codewords and superpositions
python3 main.py --experiment baseline

# 3. AWGN Noise Sweep: Hard-Decision vs Soft-MAP decoding with 95% Wilson CIs
python3 main.py --experiment noise --shots 1000

# 4. Inter-Resonator Crosstalk Sweep (0% to 15% leakage)
python3 main.py --experiment crosstalk --shots 1000

# 5. Resonator Frequency Spacing Sweep (Delta_f / kappa)
python3 main.py --experiment frequency --shots 1000

# 6. 2D Joint Phase-Space Parameter Grid (AWGN Noise x Crosstalk)
python3 main.py --experiment joint --shots 500

# 7. Run the entire experimental suite and save all figures
python3 main.py --experiment all --shots 500 --output-dir results/
```

### CLI Arguments
| Argument | Short | Description | Default |
| :--- | :---: | :--- | :---: |
| `--experiment` | `-e` | Experiment to execute: `baseline`, `verification`, `noise`, `crosstalk`, `frequency`, `joint`, or `all` | `all` |
| `--shots` | `-s` | Number of Monte Carlo shots per parameter point | `500` |
| `--output-dir` | `-o` | Output directory for figures and summaries | `results` |
| `--no-plots` | | Skip graphical plot rendering (console output only) | `False` |

---

## 📊 Publication Figures & Visualizations

The simulation generates publication-grade figures saved to `results/figures/`:

### 1. 2D IQ Constellations & 4-Tone Frequency Multiplexing
<p align="center">
  <img src="results/figures/iq_clusters.png" width="49%" alt="4-Channel IQ Scatter Plots and Decision Boundaries" />
  <img src="results/figures/multiplexed_spectrum.png" width="49%" alt="4-Tone Feedline Waveform and RF Power Spectral Density" />
</p>

### 2. Multi-Ancilla Syndrome Assignment & Confusion Matrices
<p align="center">
  <img src="results/figures/assignment_matrix_16x16.png" width="49%" alt="16x16 4-Ancilla Syndrome Assignment Matrix" />
  <img src="results/figures/syndrome_confusion_16x16.png" width="49%" alt="16x16 Syndrome Extraction Confusion Matrix" />
</p>

### 3. Decoders Under AWGN Readout Noise: Hard vs Soft-MAP
<p align="center">
  <img src="results/figures/noise_sweep.png" width="49%" alt="AWGN Noise Sweep with 95% Wilson Confidence Intervals" />
  <img src="results/figures/soft_vs_hard_comparison.png" width="49%" alt="Soft-MAP vs Hard-Decision Decoding Comparison" />
</p>

### 4. Crosstalk, Frequency Spacing & 2D Phase-Space Heatmap
<p align="center">
  <img src="results/figures/crosstalk_sweep.png" width="32%" alt="Resonator Crosstalk Leakage vs Logical Error Rate" />
  <img src="results/figures/frequency_spacing_sweep.png" width="32%" alt="Frequency Spacing Sweep Delta_f vs Linewidth kappa" />
  <img src="results/figures/joint_noise_crosstalk_heatmap.png" width="32%" alt="2D Phase-Space Heatmap of Logical Error Rate P_L(sigma, c_0)" />
</p>

---

## 🧪 Automated Testing

The repository includes a comprehensive `pytest` test suite verifying all theoretical quantum commutations, microwave transmission physics, noise properties, and integration pipelines:

```bash
python3 -m pytest -v tests/
```

```text
============================== test session starts ==============================
tests/test_integration.py::test_pipeline_low_noise_zero_error_hard_and_soft PASSED
tests/test_integration.py::test_pipeline_noise_degradation PASSED
tests/test_noise.py::test_gaussian_noise_properties PASSED
tests/test_noise.py::test_crosstalk_matrix_spatial_and_spectral PASSED
tests/test_noise.py::test_crosstalk_application PASSED
tests/test_qec.py::test_stabilizers_commutation PASSED
tests/test_qec.py::test_logical_operators_commutation PASSED
tests/test_qec.py::test_logical_codewords_stabilizers PASSED
tests/test_qec.py::test_unique_syndromes_for_all_15_errors PASSED
tests/test_qec.py::test_9qubit_ancilla_circuit_matches_all_15_errors PASSED
tests/test_qec.py::test_soft_map_decoder_noiseless PASSED
tests/test_readout.py::test_resonator_s21_transmission PASSED
tests/test_readout.py::test_iq_signal_generator_with_t1 PASSED
tests/test_readout.py::test_multiplexing_and_demodulation_noiseless_4ancillas PASSED
============================== 14 passed in 3.58s ==============================
```

---

## 📄 Manuscript & Presentation

- **Conference**: IEEE Bangalore Section — Quantum Colloquium
- **Paper Title**: *Cross-Layer Simulation of Five-Qubit Quantum Error Correction with Multiplexed Dispersive Syndrome Readout*
- **Paper Source & PDF**:
  - LaTeX source: [`main.tex`](main.tex)
  - Compiled paper: [`main.pdf`](main.pdf)
- **Slide Deck**: [`qec_optimized_5min.pptx`](qec_optimized_5min.pptx)
- **Presentation Guide**: [`conference_presentation_guide.md`](conference_presentation_guide.md)

---

## 👥 Authors & Citation

**Vadrangi Vishal Kumar**  
Department of Computer Science, Central University of Karnataka, Kalaburagi, India  
Email: `vadrangivishalk@gmail.com`

**Harini Madasu**  
Department of Mathematics, Central University of Karnataka, Kalaburagi, India  
Email: `harinimadasu6@gmail.com`

If you use this simulation framework in your research, please cite:

```bibtex
@inproceedings{kumar2026crosslayer,
  author    = {Kumar, Vadrangi Vishal and Madasu, Harini},
  title     = {Cross-Layer Simulation of Five-Qubit Quantum Error Correction with Multiplexed Dispersive Syndrome Readout},
  booktitle = {IEEE Bangalore Section Quantum Colloquium},
  year      = {2026},
  address   = {Bengaluru, India}
}
```

---

## 📜 License

This project is open-source and distributed under the [MIT License](LICENSE).
