# PROMPT 095 - Phase pairing: squeeze and lead-lag in the doubled covariance

**Generated:** 2026-11-27
**Script:** `scripts/prompt095_phase_pairing.py`
**Depends on:** P2REV-02 (window plan, preprocessing, the bar); PROMPT 094 (protocol)

Each channel is paired with a phase-shifted copy of itself, so one channel is one two-variable unit, and the 16x16 covariance of the doubled signal is decomposed as noise passed through rotations and squeezes. With

$$\Omega = \begin{pmatrix} 0 & I_8 \\ -I_8 & 0 \end{pmatrix}, \qquad R = S\,D\,S^{\mathsf T}, \qquad D = \operatorname{diag}(\nu_1, \dots, \nu_8, \nu_1, \dots, \nu_8), \qquad S^{\mathsf T}\Omega S = \Omega$$

the squeeze amounts are $r_k = \log\sigma_k(S)$ over the eight largest singular values, and the lead-lag size is

$$C_a = \tfrac{1}{2}\left(R_{xy} - R_{xy}^{\mathsf T}\right), \qquad a = \frac{\lVert C_a \rVert_F}{\lVert R_{xx} \rVert_F}$$

Conventions: 22 patients, leave-one-patient-out, strict labelling primary, 10 seeds, windows and sampling imported from P2REV-02, per-patient AUC with 95 % stratified bootstrap (2000). 19 phase-randomised surrogates per window give each window its own noise floor (pairing H only).

---

## Guards

**Guard 1 - same windows as P2REV-02.** 4790 windows rebuilt from the EDFs; the largest absolute difference between the recomputed 8x8 Ledoit-Wolf covariance and the cached row is 0.000e+00 (tolerance 1e-10), with 0 metadata mismatches.

**Guard 2 - the bar.** Rung 0 recomputes the P2REV-02 tangent-space LDA at seed 0, strict: mean raw AUC 0.770572 against the stored 0.7706, 22 patients, 0 per-patient mismatches.

**Guard 3 - the decomposition.** On the exact 2x2 matrix with unit diagonal and off-diagonal $c$, the recipe returns $r = \tfrac12\operatorname{artanh} c$ and $\nu = \sqrt{1-c^2}$ to 4.44e-16. A simulated stationary AR(1) 8-channel signal through pairing H gives $r_{\rm tot}$ = 0.006442, inside its own surrogate range [0.004324, 0.010801]. The proper part carries no squeeze: max $|r_k|$ = 3.20e-14.

**Decomposition checks.** 0 of 23950 (window, pairing) pairs failed any of the three checks.

## Results

Mean raw AUC over seeds, strict labelling (oracle bound in the last column):

| rung | input | dim | mean raw AUC | SD over seeds | mean oracle |
|---|---|---|---|---|---|
| rung0 | cached 8x8 covariance (the bar) | full | 0.7736 | 0.0090 | 0.7895 |
| rung1 | R_prop from pairing H (lead-lag) | full | 0.8028 | 0.0118 | 0.8107 |
| rung1 | R_prop from pairing H (lead-lag) | matched | 0.7723 | 0.0138 | 0.7743 |
| rung2 | R from pairing H (lead-lag and squeeze) | full | 0.8022 | 0.0120 | 0.8105 |
| rung2 | R from pairing H (lead-lag and squeeze) | matched | 0.7754 | 0.0123 | 0.7766 |
| rung3a | R from pairing L, 3 samples | full | 0.8475 | 0.0098 | 0.8671 |
| rung3a | R from pairing L, 3 samples | matched | 0.8375 | 0.0105 | 0.8593 |
| rung3b | R from pairing L, 6 samples | full | 0.8205 | 0.0068 | 0.8593 |
| rung3b | R from pairing L, 6 samples | matched | 0.8252 | 0.0109 | 0.8526 |
| rung3c | R from pairing L, 16 samples | full | 0.7672 | 0.0097 | 0.7966 |
| rung3c | R from pairing L, 16 samples | matched | 0.7595 | 0.0153 | 0.7830 |
| rung3d | R from pairing L, 32 samples | full | 0.7594 | 0.0142 | 0.8033 |
| rung3d | R from pairing L, 32 samples | matched | 0.7841 | 0.0104 | 0.8112 |

![AUC ladder](figures/auc_ladder.png)

Scalar scores with no fitting, same folds and seeds:

| score | mean raw AUC | SD over seeds | mean oracle |
|---|---|---|---|
| a@L16 | 0.7861 | 0.0065 | 0.8365 |
| a@L6 | 0.7690 | 0.0055 | 0.8253 |
| r_tot@L32 | 0.7610 | 0.0071 | 0.8353 |
| a@L3 | 0.7349 | 0.0034 | 0.7913 |
| a@H | 0.7317 | 0.0077 | 0.7831 |
| k1@L32 | 0.6829 | 0.0059 | 0.7662 |
| a@L32 | 0.6829 | 0.0076 | 0.7596 |
| r_tot@L3 | 0.5584 | 0.0075 | 0.7988 |
| excess_r_tot@H | 0.5514 | 0.0117 | 0.6345 |
| r_tot@L6 | 0.5485 | 0.0079 | 0.8250 |
| k1@H | 0.5370 | 0.0111 | 0.6667 |
| r_tot@L16 | 0.5058 | 0.0087 | 0.7691 |
| k1@L6 | 0.4568 | 0.0099 | 0.7568 |
| k1@L3 | 0.4565 | 0.0090 | 0.7791 |
| k1@L16 | 0.4536 | 0.0087 | 0.7146 |

## Verdict

**F1 PASS** - pairing H, strict: the fraction of ictal windows above floor averaged over patients is 0.1953 (95 % patient-bootstrap CI 0.1248 to 0.2861) against the 0.05 the null predicts; the interictal fraction is 0.1916.

**F2 FAIL** - pairing H, mean excess $r_{\rm tot}$ ictal minus interictal, paired over 22 patients: +0.000622 (95 % CI -0.003008 to +0.004615, Wilcoxon $p = 0.9493$, rank-biserial +0.020).

**F3 FAIL** - 0 of 6 rungs at full dimension beat rung 0 with the 95 % CI of the paired difference excluding zero.

| comparison | mean diff | 95 % CI | Wilcoxon p | Holm p | rank-biserial |
|---|---|---|---|---|---|
| rung1 - rung0 (full) | +0.0292 | -0.0126 to +0.0725 | 0.2615 | 1.0 | +0.281 |
| rung2 - rung0 (full) | +0.0286 | -0.0138 to +0.0718 | 0.3053 | 1.0 | +0.257 |
| rung3a - rung0 (full) | +0.0739 | -0.0078 to +0.1469 | 0.0172 | 0.103206 | +0.573 |
| rung3b - rung0 (full) | +0.0469 | -0.0353 to +0.1205 | 0.1207 | 0.603385 | +0.383 |
| rung3c - rung0 (full) | -0.0064 | -0.0529 to +0.0411 | 0.8237 | 1.0 | -0.059 |
| rung3d - rung0 (full) | -0.0142 | -0.0811 to +0.0510 | 1.0000 | 1.0 | -0.004 |

*Sensitivity.* with 22 patients and 10-seed averaging, PROMPT 094 could resolve paired differences of about +/-0.04 AUC; a smaller difference will not be detected here.

## Descriptive

Pairing H $r_{\rm tot}$: overall mean 0.0171, by class interictal 0.0170, preictal 0.0180, ictal 0.0168.

Pairing H $k_1$: overall mean 0.0251, by class interictal 0.0251, preictal 0.0267, ictal 0.0241.

Pairing H $a$: overall mean 0.1915, by class interictal 0.1819, preictal 0.2069, ictal 0.2646.

Pairing L, mean $r_{\rm tot}$ by delay: 3 samples 4.4119, 6 samples 2.9483, 16 samples 1.3210, 32 samples 0.5561.

![onset trajectory](figures/onset_trajectory.png)

![lead-lag maps](figures/lead_lag_maps.png)

![lag sweep](figures/lag_sweep.png)

Runtime 32821 s.
