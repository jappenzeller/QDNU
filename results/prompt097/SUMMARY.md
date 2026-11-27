# PROMPT 097 - Fed E/I unit, stage 1: one channel, two qubits, two ways of routing the signal

**Generated:** 2026-11-27
**Script:** `scripts/prompt097_fed_ei_unit.py`
**Depends on:** P2REV-02 (window plan and preprocessing); PROMPT 095 (window rebuild and guard 1)

One unit is one EEG channel with an excitatory qubit E and an inhibitory qubit I. Each sample pushes the unit and the state builds over the window. For sample $n$ with value $x_n$ and $\varphi_n = 2\pi f_0 n / f_s$ the pump is

$$R_n = \begin{pmatrix} \cos\frac{\eta x_n}{2} & -i e^{-i\varphi_n}\sin\frac{\eta x_n}{2} \\ -i e^{i\varphi_n}\sin\frac{\eta x_n}{2} & \cos\frac{\eta x_n}{2}\end{pmatrix}$$

applied to E only (Method B) or to E and to I (Method A), then E drives I, I pushes back on E, and both leak:

$$U_{EI} = |0\rangle\langle 0|_E \otimes \mathbb{1} + |1\rangle\langle 1|_E \otimes R_y(\theta), \qquad K_0 = \mathbb{1} \otimes |0\rangle\langle 0|_I + \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1-g}\end{pmatrix} \otimes |1\rangle\langle 1|_I, \qquad K_1 = \begin{pmatrix} 0 & \sqrt{g} \\ 0 & 0 \end{pmatrix} \otimes |1\rangle\langle 1|_I$$

Conventions: 22 patients, 4790 windows, 8 channels, $\gamma$ = 0.05, $f_0$ = 3, 6, 10, 20 Hz, $\theta, g \in \{0.1, 0.2, 0.4\}$ with primary cell $\theta = g = 0.2$, burn-in 2.0 s, exact 4x4 density-matrix simulation, no fitting and no classifier.

---

## Guards

**Guard 1 - same windows as P2REV-02.** PROMPT 095's rebuild and guard 1, by import: 4790 windows rebuilt from the EDFs, largest absolute difference between the recomputed 8x8 Ledoit-Wolf covariance and the cached row 0.000e+00 (tolerance 1e-10), 0 metadata mismatches, 22 patients.

**Guard 2 - valid operations.** On 1000 random two-qubit density matrices the worst trace error over the four steps is 6.661e-16 (tolerance 1e-12) and the smallest eigenvalue is 5.496e-06 (floor -1e-12). During the full run the worst trace error was 7.943e-13 and the smallest eigenvalue 8.189e-267.

**Guard 3 - resonance reference.** Couplings off, $f_0$ = 10 Hz, $\eta$ = 0.02, $\gamma$ = 0.02, input $\sqrt{2}\sin(2\pi f t)$ for 20 s at 256 Hz: mean $p_E$ over the last 10 s is 0.244996 at $f$ = 10 Hz (reference 0.245 +/- 0.005) and 9.196e-04 at $f$ = 20 Hz (below 0.002). $p_I$ stays exactly 0.

**Guard 4 - calibration reached.** One $\eta$ per frequency by bisection on the mean uncoupled $p_E$ over all interictal windows and all 8 channels, target 0.20 +/- 0.005:

| $f_0$ (Hz) | $\eta$ | mean uncoupled $p_E$ | bisection rounds |
|---|---|---|---|
| 3 | 0.112500 | 0.1954 | 3 |
| 6 | 0.175000 | 0.2042 | 2 |
| 10 | 0.256250 | 0.1982 | 4 |
| 20 | 0.425000 | 0.2048 | 2 |

**Guard 5 - methods differ only by the one wire.** Method A's code path with the pump on I disabled against Method B on 50 windows (400 series): largest absolute difference 0.000e+00 (tolerance 1e-12).

## Pre-declared items

Per patient, each quantity is averaged over that patient's interictal windows and the 8 channels at the primary cell, then A minus B is taken paired over patients (2000-resample bootstrap CI, rng 42; Wilcoxon exact with Pratt; rank-biserial).

### U1 (primary) - swing: relative swing of p_E

| $f_0$ (Hz) | mean A | mean B | A - B | 95 % CI | Wilcoxon p | $r_{rb}$ | verdict |
|---|---|---|---|---|---|---|---|
| 3 | 1.0013 | 1.0285 | -0.0272 | [-0.0300, -0.0244] | 4.768e-07 | -1.000 | B less stable |
| 6 | 0.8364 | 0.8668 | -0.0303 | [-0.0326, -0.0281] | 4.768e-07 | -1.000 | B less stable |
| 10 | 0.7760 | 0.8219 | -0.0459 | [-0.0488, -0.0430] | 4.768e-07 | -1.000 | B less stable |
| 20 | 0.7653 | 0.8149 | -0.0495 | [-0.0540, -0.0452] | 4.768e-07 | -1.000 | B less stable |

**Verdict U1: REVERSED** (A less stable at 0 of 4 frequencies, B less stable at 4).

### U2 - limits: fraction of time p_E > 0.40 or p_E < 0.01

| $f_0$ (Hz) | mean A | mean B | A - B | 95 % CI | Wilcoxon p | $r_{rb}$ | verdict |
|---|---|---|---|---|---|---|---|
| 3 | 0.1377 | 0.1441 | -0.0063 | [-0.0083, -0.0042] | 1.192e-05 | -0.937 | B less stable |
| 6 | 0.0878 | 0.0935 | -0.0057 | [-0.0083, -0.0032] | 2.05e-05 | -0.921 | B less stable |
| 10 | 0.0757 | 0.0848 | -0.0092 | [-0.0121, -0.0064] | 4.768e-07 | -1.000 | B less stable |
| 20 | 0.0795 | 0.0959 | -0.0164 | [-0.0185, -0.0143] | 4.768e-07 | -1.000 | B less stable |

**Verdict U2: REVERSED** (A less stable at 0 of 4 frequencies, B less stable at 4).

### U3 - sensitivity

| $f_0$ (Hz) | mean A | mean B | A - B | 95 % CI | Wilcoxon p | $r_{rb}$ | verdict |
|---|---|---|---|---|---|---|---|
| 3 | 0.0376 | 0.0414 | -0.0038 | [-0.0040, -0.0035] | 4.768e-07 | -1.000 | B less stable |
| 6 | 0.0536 | 0.0586 | -0.0050 | [-0.0054, -0.0046] | 4.768e-07 | -1.000 | B less stable |
| 10 | 0.0719 | 0.0810 | -0.0091 | [-0.0097, -0.0084] | 4.768e-07 | -1.000 | B less stable |
| 20 | 0.1140 | 0.1311 | -0.0171 | [-0.0184, -0.0158] | 4.768e-07 | -1.000 | B less stable |

**Verdict U3: REVERSED** (A less stable at 0 of 4 frequencies, B less stable at 4).

## Ictal windows, same three comparisons (no verdict)

| item | $f_0$ (Hz) | mean A | mean B | A - B | 95 % CI | Wilcoxon p |
|---|---|---|---|---|---|---|
| U1 | 3 | 0.8837 | 0.9171 | -0.0334 | [-0.0372, -0.0295] | 4.768e-07 |
| U1 | 6 | 0.7298 | 0.7670 | -0.0372 | [-0.0405, -0.0334] | 4.768e-07 |
| U1 | 10 | 0.6803 | 0.7358 | -0.0556 | [-0.0591, -0.0515] | 4.768e-07 |
| U1 | 20 | 0.7142 | 0.7751 | -0.0609 | [-0.0657, -0.0557] | 4.768e-07 |
| U2 | 3 | 0.0977 | 0.1111 | -0.0135 | [-0.0157, -0.0113] | 4.768e-07 |
| U2 | 6 | 0.0684 | 0.0793 | -0.0110 | [-0.0138, -0.0082] | 9.537e-07 |
| U2 | 10 | 0.0643 | 0.0767 | -0.0124 | [-0.0151, -0.0098] | 4.768e-07 |
| U2 | 20 | 0.0717 | 0.0900 | -0.0183 | [-0.0203, -0.0163] | 4.768e-07 |
| U3 | 3 | 0.0390 | 0.0433 | -0.0043 | [-0.0045, -0.0042] | 4.768e-07 |
| U3 | 6 | 0.0548 | 0.0604 | -0.0056 | [-0.0058, -0.0053] | 4.768e-07 |
| U3 | 10 | 0.0726 | 0.0827 | -0.0100 | [-0.0105, -0.0096] | 4.768e-07 |
| U3 | 20 | 0.1140 | 0.1319 | -0.0179 | [-0.0190, -0.0168] | 4.768e-07 |

## Grid agreement

| item | combinations agreeing in sign with the primary cell | of |
|---|---|---|
| U1 | 27 | 36 |
| U2 | 22 | 36 |

## Descriptive

Mean excitation by method, frequency and window kind at the primary cell (patient mean; the calibration level is 0.20 with the couplings off):

| $f_0$ (Hz) | kind | $p_E$ A | $p_E$ B | $p_I$ A | $p_I$ B |
|---|---|---|---|---|---|
| 3 | interictal | 0.1101 | 0.1146 | 0.2321 | 0.1524 |
| 3 | ictal | 0.1227 | 0.1293 | 0.2578 | 0.1723 |
| 3 | preictal | 0.1116 | 0.1161 | 0.2335 | 0.1541 |
| 6 | interictal | 0.1427 | 0.1403 | 0.2574 | 0.1689 |
| 6 | ictal | 0.1607 | 0.1581 | 0.2848 | 0.1911 |
| 6 | preictal | 0.1435 | 0.1405 | 0.2566 | 0.1687 |
| 10 | interictal | 0.1538 | 0.1482 | 0.2574 | 0.1650 |
| 10 | ictal | 0.1711 | 0.1638 | 0.2799 | 0.1824 |
| 10 | preictal | 0.1523 | 0.1459 | 0.2546 | 0.1621 |
| 20 | interictal | 0.1540 | 0.1516 | 0.2542 | 0.1612 |
| 20 | ictal | 0.1606 | 0.1565 | 0.2599 | 0.1644 |
| 20 | preictal | 0.1460 | 0.1424 | 0.2431 | 0.1505 |

Push-back lowers mean $p_E$ below the 0.20 calibration level by 3 Hz: 0.0899 (A) and 0.0854 (B), 6 Hz: 0.0573 (A) and 0.0597 (B), 10 Hz: 0.0462 (A) and 0.0518 (B), 20 Hz: 0.0460 (A) and 0.0484 (B) on interictal windows at the primary cell.

Lag of $p_I$ behind $p_E$ in ms (positive = I behind E), primary cell, interictal:

| $f_0$ (Hz) | Method A | Method B |
|---|---|---|
| 3 | +4.82 | +36.84 |
| 6 | +2.08 | +31.07 |
| 10 | +0.55 | +25.85 |
| 20 | +0.01 | +33.18 |

Per-patient AUC of the unfitted scalars (ictal against interictal, strict labelling, seed 0, mean over patients; descriptive only):

| scalar | method | 3 Hz | 6 Hz | 10 Hz | 20 Hz |
|---|---|---|---|---|---|
| mean_pE | A | 0.7101 | 0.7529 | 0.6911 | 0.5545 |
| mean_pE | B | 0.7274 | 0.7434 | 0.6545 | 0.5413 |
| mean_pI | A | 0.7207 | 0.7289 | 0.6366 | 0.5280 |
| mean_pI | B | 0.7302 | 0.7410 | 0.6404 | 0.5282 |
| final_ZZ | A | 0.4270 | 0.4555 | 0.4851 | 0.5064 |
| final_ZZ | B | 0.4150 | 0.4490 | 0.4917 | 0.5087 |

## Figures

- `figures/timecourses.png` - chb01 channel 1 at $f_0$ = 10 Hz, primary cell: three interictal and three ictal windows under A and under B.
- `figures/swing_A_vs_B.png` - per-patient relative swing, A against B, by frequency.
- `figures/lag_by_method.png` - lag of I behind E by method, frequency and kind.

Runtime 1422 s.

