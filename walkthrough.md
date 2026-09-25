# Walkthrough: 5-Qubit QEC & Multiplexed Syndrome Readout Upgrade

We have completed the full technical upgrade of the project according to the publication-level roadmap and specific design improvements.

---

## 🏛️ Summary of Implemented Upgrades

### 1. Corrected QEC Stabilizer Architecture (4 Syndrome Ancillas)
- Replaced the direct 5-data-qubit readout model with an **ancilla-assisted stabilizer extraction circuit**:
  - **5 Data Qubits** ($d_0..d_4$) + **4 Syndrome Ancillas** ($a_0..a_3$) measuring $(S_1=XZZXI, S_2=IXZZX, S_3=XIXZZ, S_4=ZXIXZ)$.
  - Exact 9-qubit unitary circuit simulation mapping stabilizer parity into the 4 ancillas before readout.

### 2. Dispersive Multiplexed Microwave Readout of Ancillas
- The physical readout line measures the **4 syndrome ancillas** using 4 frequency-multiplexed superconducting resonators.
- **Time-Resolved $T_1$ Relaxation Dynamics**: Samples continuous decay times $t_d \sim \text{Exponential}(1/T_1)$ for ancillas in $|1\rangle$, switching the cavity response dynamically from $|1\rangle$ to $|0\rangle$ to model realistic cluster distortion during finite measurement windows.
- **Independent Spatial & Spectral Crosstalk**:
  $$C_{ii} = 1, \quad C_{ij} = c_0 \, d^{|i-j|-1} \frac{1}{1 + (|f_i - f_j| / f_c)^2} \quad (i \neq j)$$

### 3. Hard-Decision vs Soft-MAP Likelihood Decoding
- **Hard-Decision LUT Decoder**: 2D Fisher LDA thresholding $\rightarrow \hat{\mathbf{s}} \in \{0, 1\}^4 \rightarrow$ Lookup Table.
- **Soft MAP Likelihood Decoder**:
  $$\hat{E} = \arg\max_E \left[ \log P(E) + \sum_{k=1}^4 \log P(IQ_k \mid s_k(E)) \right]$$
  demonstrating significant error reduction in the moderate-to-high noise regime.

### 4. Multi-Tier $16 \times 16$ Syndrome Assignment & Error Metrics
- 3-level evaluation:
  1. **Per-ancilla assignment fidelity**: $F_k = \frac{1}{2}[P(\hat{s}_k=0|0) + P(\hat{s}_k=1|1)]$
  2. **Full-syndrome exact fidelity**: $F_{\text{syn}} = P(\hat{\mathbf{s}} = \mathbf{s})$
  3. **Syndrome Hamming distance distribution**: $P(d_H(\hat{\mathbf{s}}, \mathbf{s}) = m)$ for $m=0..4$.

### 5. Statistical Rigor with 95% Wilson Confidence Intervals
- Every empirical logical error rate $\hat{P}_L$ is plotted with **95% Wilson score confidence intervals** ($P_L \pm \text{CI}$).

---

## 🔬 Experimental Verification & Results

### 1. 16-Case Dedicated Syndrome Verification Experiment

| Error Type | Pauli String | Commutation | Projective | 9-Qubit Circuit | Recovery | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Identity (I)** | `IIIII` | `0000` | `0000` | `0000` | `I` | **PASS [✓]** |
| **$X_1$** | `XIIII` | `0001` | `0001` | `0001` | `X_1` | **PASS [✓]** |
| **$Y_1$** | `YIIII` | `1011` | `1011` | `1011` | `Y_1` | **PASS [✓]** |
| **$Z_1$** | `ZIIII` | `1010` | `1010` | `1010` | `Z_1` | **PASS [✓]** |
| **$X_2$** | `IXIII` | `1000` | `1000` | `1000` | `X_2` | **PASS [✓]** |
| **$Y_2$** | `IYIII` | `1101` | `1101` | `1101` | `Y_2` | **PASS [✓]** |
| **$Z_2$** | `IZIII` | `0101` | `0101` | `0101` | `Z_2` | **PASS [✓]** |
| **$X_3$** | `IIXII` | `1100` | `1100` | `1100` | `X_3` | **PASS [✓]** |
| **$Y_3$** | `IIYII` | `1110` | `1110` | `1110` | `Y_3` | **PASS [✓]** |
| **$Z_3$** | `IIZII` | `0010` | `0010` | `0010` | `Z_3` | **PASS [✓]** |
| **$X_4$** | `IIIXI` | `0110` | `0110` | `0110` | `X_4` | **PASS [✓]** |
| **$Y_4$** | `IIIYI` | `1111` | `1111` | `1111` | `Y_4` | **PASS [✓]** |
| **$Z_4$** | `IIIZI` | `1001` | `1001` | `1001` | `Z_4` | **PASS [✓]** |
| **$X_5$** | `IIIIX` | `0011` | `0011` | `0011` | `X_5` | **PASS [✓]** |
| **$Y_5$** | `IIIIY` | `0111` | `0111` | `0111` | `Y_5` | **PASS [✓]** |
| **$Z_5$** | `IIIIZ` | `0100` | `0100` | `0100` | `Z_5` | **PASS [✓]** |

> **Result**: **16/16 cases** (100.0% exact match) verified with statevector recovery fidelity $F > 0.9999$.

---

## 📊 Publication Figures & Visualizations

### 1. 2D IQ Constellations & 4-Tone Multiplexed Spectrum
<p align="center">
  <img src="results/figures/iq_clusters.png" width="48%" alt="4-Channel IQ Scatter Plots and Decision Boundaries" />
  <img src="results/figures/multiplexed_spectrum.png" width="48%" alt="4-Tone Feedline Waveform and RF Power Spectral Density" />
</p>

### 2. $16 \times 16$ Syndrome Assignment & Confusion Matrices
<p align="center">
  <img src="results/figures/assignment_matrix_16x16.png" width="48%" alt="16x16 4-Ancilla Syndrome Assignment Matrix" />
  <img src="results/figures/syndrome_confusion_16x16.png" width="48%" alt="16x16 Syndrome Extraction Confusion Matrix" />
</p>

### 3. Noise Sweep, Soft vs Hard Comparison, and 2D Phase-Space Heatmap
<p align="center">
  <img src="results/figures/noise_sweep.png" width="48%" alt="AWGN Noise Sweep with 95% Wilson Confidence Intervals" />
  <img src="results/figures/soft_vs_hard_comparison.png" width="48%" alt="Soft-MAP vs Hard-Decision Decoding Comparison" />
</p>
<p align="center">
  <img src="results/figures/joint_noise_crosstalk_heatmap.png" width="32%" alt="2D Phase-Space Heatmap of Logical Error Rate P_L(sigma, c_0)" />
  <img src="results/figures/crosstalk_sweep.png" width="32%" alt="Resonator Crosstalk Leakage vs Logical Error Rate" />
  <img src="results/figures/frequency_spacing_sweep.png" width="32%" alt="Frequency Spacing Sweep Delta_f vs Linewidth kappa" />
</p>

---

## 🧪 Automated Testing Results

All 14 unit and integration tests passed:

```bash
$ python3 -m pytest -v tests/
============================== 14 passed in 3.32s ==============================
```
