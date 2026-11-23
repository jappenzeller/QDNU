# PROMPT 094 - Stage 1: does an E/I layer classify at 8 channels?

**Generated:** 2026-11-23
**Script:** `scripts/prompt094_ei_layer_stage1.py`
**Depends on:** P2REV-02 (cached covariances, sampling, the 0.774 bar)

There is no research with data supporting the PN DNU so far. This is the first test of it as a classifier. Expectation on record (2026-11-22): the E/I layer should beat the generic filter; it was not expected to beat the tangent-space LDA without further revision.

Conventions: 22 patients, leave-one-patient-out, windows and sampling imported from P2REV-02 (`select_windows`), strict labelling primary and preictal-inclusive secondary, 10 seeds, per-patient AUC with 95 % stratified bootstrap (2000). Zero-shot throughout: the fold basis $V$, the settings and $\alpha, \beta$ are fitted on training patients only. A layer of four coupled E/I units acts on the state

$$\rho' = V^{\mathsf T}\, \frac{C}{\operatorname{tr} C}\, V$$

with generator and gate

$$K = Q^{-1} S + \operatorname{diag}(\delta_1, \delta_1, \ldots, \delta_4, \delta_4), \qquad A = e^{K}$$

and the score is the gate's success rate

$$p = \frac{\operatorname{tr}\!\left(A\,\rho'\,A^{\mathsf T}\right)}{\lVert A \rVert_2^{\,2}}$$

---

## Guards, before any layer was fitted

Tangent-space LDA recomputed on these windows at seed 0 (strict): mean raw AUC 0.7706 against the stored P2REV-02 0.7706 over 22 patients, 0 per-patient mismatches. The windows are the same.

Regime-A $K_{\text{rot}} = Q^{-1}S$ conserves $x^{\mathsf T} Q x$: largest $|\operatorname{Re}\lambda|$ = 5.55e-17, and $\lVert K^{\mathsf T}Q + QK \rVert_\infty$ = 1.11e-16. Eigenvalues are purely imaginary to 1e-10.

**No power feature in the permitted data.** Every cached covariance is a correlation matrix: unit diagonal, $\operatorname{tr} C = 8$ for all 4790 windows of all 22 patients ($\mathrm{sd}(\log\operatorname{tr} C) = 5.7e-16$). P2REV-02 z-scores each channel before forming the covariance, so absolute power is destroyed before the cache is written. Design choice 3's "shape plus power" and "power alone" are therefore not computable here, and are not reported: the logistic regression on $(p, \log\operatorname{tr} C)$ reduces exactly to $p$. Every shape-only result below is unaffected.

## Results

Mean raw AUC over 10 seeds, strict labelling (oracle bound $\max(\mathrm{AUC}, 1-\mathrm{AUC})$ in the last column):

| method | variant | mean raw AUC | SD over seeds | mean oracle |
|---|---|---|---|---|
| ei_A | shape | 0.7346 | 0.0187 | 0.7914 |
| ei_B | shape | 0.7461 | 0.0150 | 0.8073 |
| lda36 | na | 0.7340 | 0.0141 | 0.7860 |
| template | na | 0.7146 | 0.0042 | 0.8043 |
| generic filter 0 | shape | 0.7374 | 0.0175 | 0.7956 |
| generic filter 1 | shape | 0.7732 | 0.0178 | 0.8145 |
| generic filter 2 | shape | 0.7618 | 0.0124 | 0.8234 |
| generic filter 3 | shape | 0.7467 | 0.0255 | 0.8055 |
| generic filter 4 | shape | 0.7127 | 0.0175 | 0.7755 |
| **tangent-space LDA (P2REV-02 bar)** | - | **0.7740** | 0.0085 | - |

![AUC by method](figures/auc_by_method.png)

## Verdict

**L1 FAIL** - E/I layer A (shape only) 0.7346 against the five generic filters' mean 0.7463; paired difference at seed 0 +0.0021 (95 % CI -0.0575 to +0.0587, Wilcoxon $p = 0.7262$).

**L2 NOT EVALUABLE** - "E/I layer A plus power" cannot be formed from the permitted data: there is no power feature in the cache (see above). For reference only, and *not* the pre-declared quantity: E/I layer A shape-only reaches 0.7346 against the bar 0.774, a gap of -0.0394, which is within the 0.05 margin L2 asked of the shape-plus-power number.

**L3 FAIL** - 0 of 8 learned $\kappa_k$ / $\delta_k$ have a coefficient of variation below 0.5 across the 22 folds at seed 0.

| setting | mean | SD | CV |
|---|---|---|---|
| unit1_kappa | +2.0190 | 2.6469 | 1.311 |
| unit1_delta | -11.2861 | 11.8934 | 1.054 |
| unit2_kappa | +1.8908 | 2.8689 | 1.517 |
| unit2_delta | -0.1646 | 9.7410 | 59.163 |
| unit3_kappa | +1.7114 | 3.9052 | 2.282 |
| unit3_delta | +7.9815 | 9.1355 | 1.145 |
| unit4_kappa | +3.0751 | 6.4927 | 2.111 |
| unit4_delta | +3.4692 | 15.1141 | 4.357 |

![settings by fold](figures/settings_by_fold.png)

## Paired comparisons (seed 0, primary labelling)

| comparison | mean diff | 95 % CI | Wilcoxon p | rank-biserial |
|---|---|---|---|---|
| ei_A_shape - mean(5 generic filters, shape) | +0.0021 | -0.0575 to +0.0587 | 0.7262 | +0.091 |
| ei_A_shape - lda36 | +0.0138 | -0.0540 to +0.0895 | 0.9240 | +0.032 |
| ei_A_shape - template | +0.0266 | -0.0700 to +0.1050 | 0.0854 | +0.440 |
| ei_A_shape - power | +nan | +nan to +nan | nan | +0.000 |
| ei_B_shape - ei_A_shape | +0.0176 | -0.0311 to +0.0652 | 0.7990 | +0.093 |

## Descriptive

Training loss across the 8 restarts (seed 0, strict labelling, all 22 folds pooled): ei_A min 0.4821 median 0.5577 max 0.5926; ei_B min 0.4727 median 0.5491 max 0.6351; filter0 min 0.4756 median 0.5355 max 0.5676; filter1 min 0.4572 median 0.5345 max 0.5621; filter2 min 0.4610 median 0.5274 max 0.5686; filter3 min 0.4570 median 0.5333 max 0.5834; filter4 min 0.4831 median 0.5421 max 0.5716.

Regime B: 80 of 88 unit-folds end up separating ($|g_k| > \kappa_k$) at seed 0, strict labelling.

Reference-state spectrum across folds (mean $\pm$ SD of the eight eigenvalues of the fold reference state): 0.437$\pm$0.005, 0.175$\pm$0.003, 0.137$\pm$0.001, 0.073$\pm$0.001, 0.059$\pm$0.001, 0.053$\pm$0.001, 0.048$\pm$0.001, 0.018$\pm$0.000.

Mean success rate $p$ of the E/I A gate on held-out windows: class 0 0.1101, class 1 0.1353.

Runtime 15339 s.
