# PROMPT 096 - All channel pairings: noise levels and squeezes of the 8x8 covariance

**Generated:** 2026-11-27
**Script:** `scripts/prompt096_all_pairings.py`
**Depends on:** P2REV-02 (cached covariances, sampling); PROMPT 095 (the decomposition routine and its checks)

Eight channels split into four two-variable units. There are 105 ways to do it, and within a pair the order matters, which gives 840 configurations. With

$$\Omega = \begin{pmatrix} 0 & I_4 \\ -I_4 & 0 \end{pmatrix}, \qquad C_q = S\,D\,S^{\mathsf T}, \qquad D = \operatorname{diag}(\nu_1,\dots,\nu_4,\nu_1,\dots,\nu_4), \qquad S^{\mathsf T}\Omega S = \Omega$$

the squeezes are $r_k = \log\sigma_k(S)$ and $r_{\text{tot}} = \sum_k r_k$. Every cached window of the 22 patients is decomposed under every configuration.

Exploratory: there is nothing pre-declared here, so there are no Verdict lines.

Note on scale: the cached covariances are correlation matrices with unit diagonal. For one pair of channels taken alone with correlation $c$ the squeeze is $\tfrac12\operatorname{artanh}(c)$, so pair-by-pair values would only restate the correlations. The joint four-unit decomposition used here is not that.

---

## Guards

**Guard 1 - the invariant.** $\prod_k \nu_k = \sqrt{\det C}$ over 4023600 (window, configuration) decompositions: max relative error 1.522e-13, tolerance 1e-08.

**Guard 2 - orientation algebra**, 200 random (window, matching) combinations, tolerance 1e-08:

| part | statement | max deviation | violations |
|---|---|---|---|
| a | swapping inside all four pairs leaves $\nu_k$ and $r_k$ unchanged | 1.288e-14 | 0 |
| b | swapping inside one pair equals flipping the sign of one channel of that pair | 1.882e-14 | 0 |
| c | flipping the sign of both channels of a pair changes nothing | 1.277e-15 | 0 |

**Guard 3 - the PROMPT 095 decomposition checks.** 0 failures of 4023600 (window, configuration) pairs at tolerance 1e-08.

## 1. What depends on the pairing

Per window, across the 840 configurations, averaged over windows, kinds and patients:

| quantity | mean CV | range of patient-kind mean CV | mean value |
|---|---|---|---|
| r_tot | 0.1303 | 0.1097 to 0.1478 | 1.4297 |
| r1 | 0.1491 | 0.1287 to 0.1699 | 0.6385 |
| nu1 | 0.1831 | 0.1197 to 0.2827 | 1.5100 |
| nu4 | 0.1827 | 0.1255 to 0.2474 | 0.2106 |

## 2. Class contrast per configuration

AUC of $r_{\rm tot}$ with no fitting, strict labelling, 10 seeds, point AUCs only. Mean over patients: 0.3679 across the 840 configurations, range 0.2474 to 0.5487, SD over configurations 0.0425.

Best orientation of each of the 105 matchings: mean 0.4242.

Kendall's $W$ over the 22 patients on the 840-configuration ranking: **0.1569**.

![AUC by configuration](figures/matching_auc_ranked.png)

Top five configurations by mean AUC:

| rank | config_id | matching | orientation | pairs | mean AUC | SD over patients |
|---|---|---|---|---|---|---|
| 1 | 447 | 55 | 7 | FP1-F7>FP2-F8|FP2-F4>F7-T7|F8-T8>FP1-F3|F4-C4>F3-C3 | 0.5487 | 0.3011 |
| 2 | 379 | 47 | 3 | FP1-F7>FP2-F8|FP1-F3>F7-T7|F4-C4>F3-C3|F8-T8>FP2-F4 | 0.4911 | 0.2804 |
| 3 | 435 | 54 | 3 | FP1-F7>FP2-F8|FP2-F4>F7-T7|F3-C3>FP1-F3|F8-T8>F4-C4 | 0.4904 | 0.3309 |
| 4 | 215 | 26 | 7 | FP1-F7>FP1-F3|FP2-F4>F7-T7|F4-C4>F3-C3|F8-T8>FP2-F8 | 0.4897 | 0.3008 |
| 5 | 471 | 58 | 7 | FP1-F7>FP2-F8|F4-C4>F7-T7|F8-T8>FP1-F3|FP2-F4>F3-C3 | 0.4875 | 0.3074 |

Bottom five:

| rank | config_id | matching | orientation | pairs | mean AUC | SD over patients |
|---|---|---|---|---|---|---|
| 836 | 544 | 68 | 0 | FP1-F7>F8-T8|F7-T7>FP2-F8|FP1-F3>F4-C4|F3-C3>FP2-F4 | 0.2674 | 0.2393 |
| 837 | 568 | 71 | 0 | FP1-F7>F8-T8|F7-T7>FP2-F4|FP1-F3>F4-C4|F3-C3>FP2-F8 | 0.2592 | 0.2503 |
| 838 | 776 | 97 | 0 | FP1-F7>F4-C4|F7-T7>FP2-F8|FP1-F3>F8-T8|F3-C3>FP2-F4 | 0.2528 | 0.2284 |
| 839 | 444 | 55 | 4 | FP1-F7>FP2-F8|F7-T7>FP2-F4|FP1-F3>F8-T8|F4-C4>F3-C3 | 0.2513 | 0.2369 |
| 840 | 594 | 74 | 2 | FP1-F7>F8-T8|F7-T7>F4-C4|FP2-F4>FP1-F3|F3-C3>FP2-F8 | 0.2474 | 0.2294 |

### Held-out selection

| labelling | chosen on 21 training patients | mean over all 840 | random configuration (100 draws) | chosen - all | distinct configurations chosen |
|---|---|---|---|---|---|
| original | 0.6253 | 0.5490 | 0.5496 | +0.0764 | 5 |
| strict | 0.7126 | 0.6305 | 0.6304 | +0.0821 | 4 |

The tangent-space LDA bar is 0.774, printed for reference only.

## 3. Movement through a seizure

PCA on 1712 selected windows by 6720 features (four $r_k$ and four $\log\nu_k$ for all 840 configurations). Components for 95 % of the variance: **158**. Numerical rank: 1711. The 8x8 correlation matrix has 28 free entries.

Explained variance ratio, first ten: 0.5848, 0.0482, 0.0393, 0.0259, 0.0202, 0.0174, 0.0131, 0.0111, 0.0089, 0.0082.

![onset paths](figures/onset_paths.png)

![onset paths by patient](figures/onset_paths_by_patient.png)

## 4. Which pairs matter

Each of the 28 channel pairs appears in 15 matchings, so in 120 configurations. Mean over those 120 and over patients of (ictal mean $r_{\rm tot}$ minus interictal mean $r_{\rm tot}$).

| channel a | channel b | mean difference | SD over patients |
|---|---|---|---|
| F7-T7 | F3-C3 | -0.15057 | 0.32094 |
| FP1-F3 | FP2-F4 | -0.15873 | 0.28100 |
| FP2-F8 | FP2-F4 | -0.16177 | 0.31498 |
| F8-T8 | F4-C4 | -0.16203 | 0.31132 |
| F3-C3 | F8-T8 | -0.16232 | 0.29486 |
| ... | | | |
| F3-C3 | FP2-F8 | -0.20921 | 0.33421 |
| FP1-F3 | F4-C4 | -0.21027 | 0.34900 |
| FP1-F7 | F8-T8 | -0.21042 | 0.34341 |
| F7-T7 | FP2-F8 | -0.21596 | 0.33980 |
| F3-C3 | FP2-F4 | -0.21605 | 0.34779 |

![pair contrast](figures/pair_contrast.png)

Runtime 94 s.
