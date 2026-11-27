# PROMPT 098 - Fed E/I unit: wiring at matched level, then the classical twin

**Generated:** 2026-11-27
**Script:** `scripts/prompt098_matched_and_twin.py`
**Depends on:** PROMPT 097 (the unit, its calibration, its window cache and helpers); P2REV-02 (window plan, `select_windows`, `run_fold_lda`)

Part 1 repeats PROMPT 097's Method A against Method B at a matched excitatory level: each method gets its own pump size, found with the couplings on, so that the mean $p_E$ over all interictal windows and all 8 channels after burn-in is 0.15 $\pm$ 0.003. Part 2 builds a four-rung ladder from a linear band-power measure up to the full unit. The unit itself is imported from PROMPT 097 unchanged.

Rung 0 is the classical twin of the pump:

$$a_n = \sqrt{1-\gamma}\,\left(a_{n-1} + x_n\,e^{-i\varphi_n}\right), \qquad a_{-1} = 0, \qquad \varphi_n = \frac{2\pi f_0 n}{f_s}$$

and its value is the mean of $|a_n|^2$ after burn-in; the leak multiplies after the input is added, matching the unit's pump-then-leak order.

Conventions: 22 patients, 4790 windows, 8 channels, $\gamma$ = 0.05, $f_0$ = 3, 6, 10, 20 Hz, cells $\theta = g = 0.2$ (primary) and $\theta = 0.4$, $g = 0.2$, burn-in 2.0 s, exact 4x4 density-matrix simulation, strict labelling primary and preictal-inclusive secondary, seeds 0-9.

---

## Guards

**Guard 1 - PROMPT 097's guards 1, 2 and 3, by import.** Guard 1: 4790 windows rebuilt from the EDFs, largest absolute difference between the recomputed 8x8 Ledoit-Wolf covariance and the cached P2REV-02 row 0.000e+00 (tolerance 1e-10), 0 metadata mismatches, 22 patients; PROMPT 097's cached samples differ from the rebuild by 0.000e+00. Guard 2: on 1000 random two-qubit density matrices the worst trace error over the four steps is 6.661e-16 (tolerance 1e-12) and the smallest eigenvalue 5.496e-06. Guard 3: mean $p_E$ over the last 10 s is 0.244996 at $f$ = 10 Hz (reference 0.245 +/- 0.005) and 9.196e-04 at $f$ = 20 Hz (below 0.002), with $p_I$ exactly 0.

**Guard 2 - rung 2 reproduces PROMPT 097.** Mean $p_E$ per patient, method, frequency and kind at the primary cell against `results/prompt097/patient_means.csv.gz`: 528 values compared, largest absolute difference 0.000e+00 once the recomputation is rounded to the reference table's 8 decimals (tolerance 1e-09), 4.999e-09 unrounded, 0 window-count mismatches.

**Guard 3 - rung 0 is the small-pump limit.** On 50 windows (400 series) of chb01, with $\eta$ = 0.001 and the couplings off, mean $p_E$ divided by $(\eta/2)^2$ against the rung-0 value (bar 0.01 relative):

| $f_0$ (Hz) | rung 0 | mean $p_E$ / $(\eta/2)^2$ | relative difference of means | worst per series |
|---|---|---|---|---|
| 3 | 318.33 | 318.162 | 5.262e-04 | 3.808e-03 |
| 6 | 113.623 | 113.599 | 2.098e-04 | 1.342e-03 |
| 10 | 41.9659 | 41.9628 | 7.375e-05 | 5.668e-04 |
| 20 | 8.40521 | 8.4051 | 1.398e-05 | 4.470e-05 |

**Guard 4 - matching reached.** 16 $\eta$ values (4 frequencies x 2 methods x 2 cells), each inside the target band 0.15 +/- 0.003, 66 cohort evaluations in all.

## Part 1 - wiring difference at matched level

| cell | method | $f_0$ (Hz) | $\eta$ | mean coupled $p_E$ | bisection rounds |
|---|---|---|---|---|---|
| $\theta$ = 0.2, $g$ = 0.2 | A | 3 | 0.158203 | 0.1523 | 1 |
| $\theta$ = 0.2, $g$ = 0.2 | A | 6 | 0.185938 | 0.1509 | 2 |
| $\theta$ = 0.2, $g$ = 0.2 | A | 10 | 0.249844 | 0.1502 | 3 |
| $\theta$ = 0.2, $g$ = 0.2 | A | 20 | 0.414375 | 0.1501 | 3 |
| $\theta$ = 0.2, $g$ = 0.2 | B | 3 | 0.149414 | 0.1491 | 2 |
| $\theta$ = 0.2, $g$ = 0.2 | B | 6 | 0.185938 | 0.1481 | 2 |
| $\theta$ = 0.2, $g$ = 0.2 | B | 10 | 0.256250 | 0.1482 | 0 |
| $\theta$ = 0.2, $g$ = 0.2 | B | 20 | 0.425000 | 0.1515 | 0 |
| $\theta$ = 0.4, $g$ = 0.2 | A | 3 | 0.214233 | 0.1497 | 3 |
| $\theta$ = 0.4, $g$ = 0.2 | A | 6 | 0.218750 | 0.1520 | 0 |
| $\theta$ = 0.4, $g$ = 0.2 | A | 10 | 0.243438 | 0.1486 | 2 |
| $\theta$ = 0.4, $g$ = 0.2 | A | 20 | 0.414375 | 0.1505 | 3 |
| $\theta$ = 0.4, $g$ = 0.2 | B | 3 | 0.233459 | 0.1477 | 2 |
| $\theta$ = 0.4, $g$ = 0.2 | B | 6 | 0.246094 | 0.1480 | 1 |
| $\theta$ = 0.4, $g$ = 0.2 | B | 10 | 0.288281 | 0.1492 | 1 |
| $\theta$ = 0.4, $g$ = 0.2 | B | 20 | 0.464844 | 0.1502 | 3 |

### M1 (pre-declared) - relative swing of $p_E$, primary cell

| $f_0$ (Hz) | mean A | mean B | A - B | 95 % CI | Wilcoxon p | $r_{rb}$ | verdict |
|---|---|---|---|---|---|---|---|
| 3 | 0.8434 | 0.8960 | -0.0525 | [-0.0551, -0.0500] | 4.768e-07 | -1.000 | B less stable |
| 6 | 0.8097 | 0.8415 | -0.0318 | [-0.0340, -0.0295] | 4.768e-07 | -1.000 | B less stable |
| 10 | 0.7874 | 0.8219 | -0.0345 | [-0.0380, -0.0308] | 4.768e-07 | -1.000 | B less stable |
| 20 | 0.7769 | 0.8149 | -0.0379 | [-0.0431, -0.0328] | 4.768e-07 | -1.000 | B less stable |

**Verdict M1: HOLDS** (A less stable at 0 of 4 frequencies, B less stable at 4).

### Reported without a verdict - $\theta$ = 0.4, $g$ = 0.2

| $f_0$ (Hz) | mean A | mean B | A - B | 95 % CI | Wilcoxon p | $r_{rb}$ | verdict |
|---|---|---|---|---|---|---|---|
| 3 | 0.8805 | 0.8485 | +0.0320 | [+0.0276, +0.0367] | 4.768e-07 | +1.000 | A less stable |
| 6 | 0.8557 | 0.8050 | +0.0506 | [+0.0458, +0.0560] | 4.768e-07 | +1.000 | A less stable |
| 10 | 0.8224 | 0.7577 | +0.0646 | [+0.0578, +0.0724] | 4.768e-07 | +1.000 | A less stable |
| 20 | 0.7732 | 0.7533 | +0.0198 | [+0.0142, +0.0263] | 4.768e-06 | +0.960 | A less stable |

Mean $p_I$, lag of $p_I$ behind $p_E$ and the 1/e autocorrelation time of $p_E$, interictal windows, by method, frequency and cell:

| $\theta$, $g$ | $f_0$ (Hz) | $p_I$ A | $p_I$ B | lag A (ms) | lag B (ms) | $\tau_{1/e}$ A (ms) | $\tau_{1/e}$ B (ms) |
|---|---|---|---|---|---|---|---|
| 0.2, 0.2 | 3 | 0.2819 | 0.1890 | 3.3942 | 34.8674 | 109.9555 | 83.7840 |
| 0.2, 0.2 | 6 | 0.2668 | 0.1767 | 1.8400 | 30.5574 | 111.5055 | 81.5236 |
| 0.2, 0.2 | 10 | 0.2532 | 0.1650 | 0.6114 | 25.8464 | 108.0876 | 78.4620 |
| 0.2, 0.2 | 20 | 0.2499 | 0.1612 | 0.0116 | 33.1809 | 100.4136 | 75.1703 |
| 0.4, 0.2 | 3 | 0.3417 | 0.2999 | 6.9535 | 20.3779 | 101.8385 | 83.3839 |
| 0.4, 0.2 | 6 | 0.3322 | 0.2942 | 7.2308 | 20.1462 | 99.5528 | 81.2113 |
| 0.4, 0.2 | 10 | 0.3072 | 0.2822 | 6.2139 | 18.3427 | 99.8291 | 79.6768 |
| 0.4, 0.2 | 20 | 0.2890 | 0.2644 | 0.2165 | 15.9869 | 101.7132 | 87.1991 |

## Part 2 - the classical twin

Rungs: 0 linear band power through the unit's own filter; 1 one leaking qubit with the couplings off; 2A and 2B the full unit at the primary cell under Method A and Method B. Rungs 1, 2A and 2B use PROMPT 097's uncoupled calibration ($\eta$ = 0.1125 at 3 Hz, 0.175 at 6 Hz, 0.25625 at 10 Hz, 0.425 at 20 Hz).

### Ladder, strict labelling (mean per-patient AUC over 10 seeds, oracle in brackets)

| rung | scalar 3 Hz | scalar 6 Hz | scalar 10 Hz | scalar 20 Hz | readout32 |
|---|---|---|---|---|---|
| 0 | 0.5397 (0.7659) | 0.6676 (0.7609) | 0.5829 (0.7491) | 0.5082 (0.7578) | 0.6992 (0.8074) |
| 1 | 0.7273 (0.7886) | 0.7240 (0.8026) | 0.6349 (0.7762) | 0.5262 (0.7807) | 0.7255 (0.7890) |
| 2A | 0.7062 (0.7625) | 0.7535 (0.8076) | 0.7032 (0.7586) | 0.5607 (0.7708) | 0.7435 (0.7946) |
| 2B | 0.7262 (0.7799) | 0.7441 (0.8044) | 0.6669 (0.7602) | 0.5471 (0.7735) | 0.7340 (0.8041) |

### Ladder, original labelling (mean per-patient AUC over 10 seeds, oracle in brackets)

| rung | scalar 3 Hz | scalar 6 Hz | scalar 10 Hz | scalar 20 Hz | readout32 |
|---|---|---|---|---|---|
| 0 | 0.5562 (0.6828) | 0.6099 (0.7013) | 0.5385 (0.6691) | 0.4538 (0.6842) | 0.6247 (0.6615) |
| 1 | 0.6390 (0.7017) | 0.5957 (0.7095) | 0.5339 (0.6963) | 0.4546 (0.7054) | 0.6141 (0.6593) |
| 2A | 0.6292 (0.7080) | 0.6298 (0.7003) | 0.5734 (0.6832) | 0.4809 (0.6870) | 0.6353 (0.6819) |
| 2B | 0.6380 (0.7131) | 0.6127 (0.6914) | 0.5474 (0.6868) | 0.4707 (0.6970) | 0.6280 (0.6790) |

The P2REV-02 tangent-space LDA bar is 0.774 over 10 seeds (36 trained features, strict labelling), printed for reference only.

### Paired tests on seed-averaged AUCs, strict labelling

| comparison | score | mean difference | 95 % CI | Wilcoxon p | Holm p | $r_{rb}$ |
|---|---|---|---|---|---|---|
| rung 1 - rung 0 | scalar 3 Hz | +0.1877 | [+0.0866, +0.3013] | 0.001673 | 0.006691 | +0.731 |
| rung 1 - rung 0 | scalar 6 Hz | +0.0564 | [-0.0292, +0.1506] | 0.2615 | 0.6663 | +0.281 |
| rung 1 - rung 0 | scalar 10 Hz | +0.0520 | [-0.0083, +0.1286] | 0.2615 | 0.6663 | +0.286 |
| rung 1 - rung 0 | scalar 20 Hz | +0.0180 | [-0.0169, +0.0503] | 0.2221 | 0.6663 | +0.304 |
| rung 1 - rung 0 | readout32 | +0.0263 | [-0.0618, +0.1102] | 0.3209 | 0.3209 | +0.249 |
| rung 2A - rung 1 | scalar 3 Hz | -0.0212 | [-0.0719, +0.0295] | 0.2902 | 0.5804 | -0.262 |
| rung 2A - rung 1 | scalar 6 Hz | +0.0295 | [-0.0543, +0.1201] | 0.7745 | 0.7745 | +0.075 |
| rung 2A - rung 1 | scalar 10 Hz | +0.0683 | [+0.0086, +0.1366] | 0.08541 | 0.2562 | +0.423 |
| rung 2A - rung 1 | scalar 20 Hz | +0.0345 | [+0.0044, +0.0610] | 0.009274 | 0.0371 | +0.621 |
| rung 2A - rung 1 | readout32 | +0.0180 | [-0.0317, +0.0722] | 0.8237 | 0.8237 | +0.059 |
| rung 2B - rung 1 | scalar 3 Hz | -0.0011 | [-0.0432, +0.0431] | 0.5028 | 1 | -0.170 |
| rung 2B - rung 1 | scalar 6 Hz | +0.0201 | [-0.0409, +0.0837] | 0.8736 | 1 | +0.043 |
| rung 2B - rung 1 | scalar 10 Hz | +0.0319 | [+0.0022, +0.0641] | 0.09173 | 0.2752 | +0.415 |
| rung 2B - rung 1 | scalar 20 Hz | +0.0209 | [+0.0035, +0.0367] | 0.007443 | 0.02977 | +0.636 |
| rung 2B - rung 1 | readout32 | +0.0086 | [-0.0359, +0.0541] | 0.8987 | 0.8987 | +0.036 |
| rung 2A - rung 0 | scalar 3 Hz | +0.1665 | [+0.0579, +0.2755] | 0.004151 | 0.01661 | +0.676 |
| rung 2A - rung 0 | scalar 6 Hz | +0.0859 | [-0.0423, +0.2107] | 0.1465 | 0.1968 | +0.360 |
| rung 2A - rung 0 | scalar 10 Hz | +0.1203 | [+0.0371, +0.2187] | 0.05425 | 0.1627 | +0.470 |
| rung 2A - rung 0 | scalar 20 Hz | +0.0525 | [+0.0096, +0.0934] | 0.09841 | 0.1968 | +0.407 |
| rung 2A - rung 0 | readout32 | +0.0443 | [-0.0530, +0.1234] | 0.1055 | 0.1055 | +0.399 |

### T1 (pre-declared) - rung 2A minus rung 0 on the 32-feature readout

Mean raw AUC 0.7435 (rung 2A) against 0.6992 (rung 0), difference +0.0443, 95 % CI [-0.0530, +0.1234], Wilcoxon p 0.1055, $r_{rb}$ +0.399, 22 patients.

**Verdict T1: NO DIFFERENCE**.

## Figures

- `figures/matched_swing.png` - per-patient relative swing, A against B, at both cells and all four frequencies, at the matched level.
- `figures/twin_ladder.png` - mean per-patient AUC by rung for the four scalar scores and the 32-feature readout, both labellings, with the P2REV-02 bar.

Runtime 995 s.
