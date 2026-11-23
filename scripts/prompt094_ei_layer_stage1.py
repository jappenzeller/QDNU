#!/usr/bin/env python3
"""
================================================================================
PROMPT 094 - Stage 1: does an E/I layer classify at 8 channels? (classical twin)
================================================================================

A layer of four coupled E/I units acts on the covariance state of a 20 s window.
The score is how often the gate would succeed. The question is whether that
score separates seizure from non-seizure windows on patients the layer was not
fitted to, and whether the E/I form does better than a generic filter with the
same number of settings.

There is no research with data supporting the PN DNU so far. This is the first
test of it as a classifier.

--------------------------------------------------------------------------------
EXPECTATION BLOCK  (written into this script before it was run)
--------------------------------------------------------------------------------

    Jim's stated expectation (2026-11-22): "with this setup, i'm not sure it
    will beat the LDA without further revision, it should beat the generic
    filter."

    As predictions: L1 passes (the E/I layer beats the generic filter of the
    same size). The E/I layer does not exceed tangent-space LDA at 0.774;
    whether it comes within 0.05 (L2) was not stated. Nothing was stated about
    L3 (stability of the learned settings). An E/I layer that fails to beat the
    generic filter is the surprise, and it would mean the E/I form is not
    helping in this setup.

--------------------------------------------------------------------------------
PRE-DECLARED  (written into this script before it was run; all three are
reported whatever they show)
--------------------------------------------------------------------------------

    L1 - structure helps.
        E/I layer A, shape only, exceeds the mean of the five generic filters
        in mean raw AUC, with the 95 % CI of the paired difference excluding
        zero.

    L2 - competitive.
        E/I layer A plus power is within 0.05 of 0.774 in mean raw AUC.

    L3 - settings are stable.
        Across the 22 folds, the learned kappa_k and delta_k of each unit have
        a coefficient of variation below 0.5 at seed 0. If the folds learn
        unrelated settings, the "settings explain the state" output of the
        analyzer has no meaning yet.

--------------------------------------------------------------------------------
DESIGN (the four choices, defaults of 2026-11-22)
--------------------------------------------------------------------------------

1. What the units act on. Per LOSO fold: normalise every training interictal
   window's covariance to trace one, average them, take the eigenvectors of
   that average in descending eigenvalue order as the columns of V. Units pair
   them in order (1,2), (3,4), (5,6), (7,8). Every window's state is

       rho' = V^T (C / tr C) V

2. The score. Rotation part follows the coupling rule. For unit k with
   asymmetry g_k and coupling kappa_k:

       Q_k = [[kappa, -g], [-g, kappa]]
       S_k = (kappa^2 - g^2) [[0, -1], [1, 0]]

   Q is block-diagonal of the four Q_k; S is block-diagonal of the four S_k
   plus a neighbour link of strength c between the first elements of adjacent
   units (S[2i, 2i+2] = -c, S[2i+2, 2i] = +c, zero-based). Then

       K_rot = Q^{-1} S

   The gain part is diagonal: unit k has gain difference delta_k on both of its
   elements, the four summing to zero:

       K = K_rot + diag(d1, d1, d2, d2, d3, d3, d4, d4)

   The gate is A = exp(K) (time fixed at one, absorbed into the settings). The
   score of a window is the gate's success rate

       p = tr(A rho' A^T) / ||A||_2^2

3. Shape only, and shape plus power. Shape only: p. Shape plus power: logistic
   regression on (p, log tr C) fitted on the training fold. Power alone,
   log tr C, as a reference.

4. How settings are learned. Twelve free settings: g_k and kappa_k for four
   units (8), three free gain differences (the fourth is minus their sum), and
   c. Fit on the training fold by minimising the cross-entropy of
   sigmoid(alpha (p - beta)), with alpha and beta fitted too. L-BFGS-B with
   numerical gradients, 8 random restarts, keep the lowest training loss,
   record every restart's final loss.

   Regime A (default, rotation route): units held oscillatory,
       |g_k| <= 0.95 kappa_k, via g_k = 0.95 kappa_k tanh(u_k), kappa_k > 0.
   Regime B (reported, not judged): g_k unconstrained, units may separate;
       each unit's block is built directly as [[g, -kappa], [kappa, -g]] and
       the neighbour link c is an antisymmetric entry in K itself.

Comparators (same folds, windows, seeds): tangent-space LDA bar from P2REV-02
(0.774); five generic filters with 12 free entries at random positions;
shrinkage LDA on the 36 upper-triangle entries of rho'; template overlap with
no settings.

Protocol identical to P2REV-02: 22 patients, leave-one-patient-out, strict
labelling primary / preictal-inclusive secondary, the imported window-sampling
function and seeds, per-patient AUC with 95 % stratified bootstrap (2000),
paired comparisons over the 22 patients (bootstrap CI of the mean paired
difference, Wilcoxon exact with Pratt ties, rank-biserial). Zero-shot: nothing
from the held-out patient fits the basis, the settings, or alpha/beta.

Data: results/p2rev02/cache/chbNN.npz only. No EDF reading, no hardware, no
quantum simulation. Everything is 8x8 linear algebra.

FINDING AT RUN TIME (2026-11-23), recorded here because it changes what is
measurable: every cached covariance is a CORRELATION matrix - unit diagonal,
tr C == 8.000000 for all 4790 windows of all 22 patients. P2REV-02 builds the
cache from `preprocess_eeg`, which z-scores each channel before the covariance
is formed (sagemaker/train_full_cohort.py, "Z-score normalization per
channel"), so absolute power is destroyed before the cache is written. Design
choice 3's "shape plus power" and "power alone" are therefore not computable
from the permitted data: log tr C is a constant, the logistic regression on
(p, log tr C) reduces exactly to p, and an AUC computed on log tr C ranks
nothing but 1e-15 floating-point noise. The script detects this, refuses to
emit those AUCs, and reports L2 as NOT EVALUABLE as pre-declared. Everything
else - L1, L3, both regimes, all comparators - is unaffected, because they are
shape-only by construction.

Usage:
    python scripts/prompt094_ei_layer_stage1.py [--seeds 0,1,...] [--jobs N]
                                                [--labellings strict,original]

Author: Claude Code
Date: 2026-11-23
================================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zlib
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

OUT_DIR = PROJECT_ROOT / 'results' / 'prompt094'
FIG_DIR = OUT_DIR / 'figures'
P2REV02_DIR = PROJECT_ROOT / 'results' / 'p2rev02'

# ---- protocol constants, all inherited from P2REV-02 ------------------------
N_UNITS = 4
N_CH = 8
N_RESTARTS = 8
N_BOOT = 2000
BOOT_SEED = 42
SEEDS = list(range(10))
LABELLINGS = ['strict', 'original']     # strict primary, preictal-inclusive secondary
LDA_BAR = 0.774                          # P2REV-02 strict tier3 raw, mean over seeds
GAIN_CAP = 0.95                          # |g_k| <= 0.95 kappa_k in regime A
N_FILTERS = 5
FILTER_ENTRIES = 12
L3_CV_MAX = 0.5
L2_MARGIN = 0.05
LDA_MATCH_TOL = 1e-6                     # guard tolerance vs stored P2REV-02 AUCs
POWER_SD_MIN = 1e-9                      # log tr C spread below this = no power feature

METHODS_FITTED = ['ei_A', 'ei_B'] + [f'filter{i}' for i in range(N_FILTERS)]


def log(msg=''):
    print(msg, flush=True)


# =============================================================================
# GATE ALGEBRA
# =============================================================================

def softplus(x):
    return np.logaddexp(0.0, x) + 1e-6


def unpack(theta, regime):
    """Optimisation vector -> (g, kappa, delta, c, alpha, beta)."""
    v, u = theta[0:4], theta[4:8]
    d3, c = theta[8:11], theta[11]
    alpha, beta = theta[12], theta[13]
    if regime == 'A':
        kappa = softplus(v)
        g = GAIN_CAP * kappa * np.tanh(u)
    else:                                  # B: both free
        kappa = v
        g = u
    delta = np.concatenate([d3, [-d3.sum()]])
    return g, kappa, delta, c, alpha, beta


def build_K(g, kappa, delta, c, regime):
    """The layer generator K (8x8)."""
    K = np.zeros((N_CH, N_CH))
    if regime == 'A':
        Q = np.zeros((N_CH, N_CH))
        S = np.zeros((N_CH, N_CH))
        for k in range(N_UNITS):
            i = 2 * k
            Q[i:i + 2, i:i + 2] = [[kappa[k], -g[k]], [-g[k], kappa[k]]]
            w = kappa[k] ** 2 - g[k] ** 2
            S[i:i + 2, i:i + 2] = [[0.0, -w], [w, 0.0]]
        for i in range(0, 2 * (N_UNITS - 1), 2):     # neighbour link inside S
            S[i, i + 2] = -c
            S[i + 2, i] = c
        K = np.linalg.solve(Q, S)                    # K_rot = Q^{-1} S
    else:
        for k in range(N_UNITS):
            i = 2 * k
            K[i:i + 2, i:i + 2] = [[g[k], -kappa[k]], [kappa[k], -g[k]]]
        for i in range(0, 2 * (N_UNITS - 1), 2):     # neighbour link inside K
            K[i, i + 2] = -c
            K[i + 2, i] = c
    K = K + np.diag(np.repeat(delta, 2))
    return K


def build_K_filter(theta_entries, positions):
    """Generic filter generator: 12 free entries at fixed random positions."""
    G = np.zeros((N_CH, N_CH))
    G[positions[:, 0], positions[:, 1]] = theta_entries
    return G


def gate_scores(K, rho_flat):
    """p = tr(A rho' A^T)/||A||_2^2 for every window. rho_flat is (N, 64)."""
    A = expm(K)
    M = A.T @ A
    nrm = np.linalg.norm(A, 2) ** 2
    if not np.isfinite(nrm) or nrm <= 0:
        return None
    p = rho_flat @ M.reshape(-1) / nrm
    return p


def xent(p, y, alpha, beta):
    z = np.clip(alpha * (p - beta), -40.0, 40.0)
    s = 1.0 / (1.0 + np.exp(-z))
    s = np.clip(s, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(s) + (1 - y) * np.log(1 - s)))


def make_loss(rho_flat, y, regime, positions=None):
    def loss(theta):
        try:
            if positions is None:
                g, kappa, delta, c, alpha, beta = unpack(theta, regime)
                K = build_K(g, kappa, delta, c, regime)
            else:
                K = build_K_filter(theta[:FILTER_ENTRIES], positions)
                alpha, beta = theta[FILTER_ENTRIES], theta[FILTER_ENTRIES + 1]
            p = gate_scores(K, rho_flat)
            if p is None or not np.all(np.isfinite(p)):
                return 1e3
            return xent(p, y, alpha, beta)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return 1e3
    return loss


def fit_gate(rho_flat, y, regime, seed, positions=None):
    """8 random restarts of L-BFGS-B; keep the lowest training loss."""
    n_par = (FILTER_ENTRIES + 2) if positions is not None else 14
    loss = make_loss(rho_flat, y, regime, positions)
    rng = np.random.default_rng(seed)
    best, losses = None, []
    for r in range(N_RESTARTS):
        if positions is not None:
            x0 = np.concatenate([rng.normal(0, 0.3, FILTER_ENTRIES),
                                 [rng.uniform(1.0, 8.0), rng.uniform(0.2, 0.8)]])
        elif regime == 'A':
            x0 = np.concatenate([rng.normal(0, 0.5, 4),        # v -> kappa
                                 rng.normal(0, 0.5, 4),        # u -> g
                                 rng.normal(0, 0.2, 3),        # deltas
                                 [rng.normal(0, 0.2)],         # c
                                 [rng.uniform(1.0, 8.0), rng.uniform(0.2, 0.8)]])
        else:
            x0 = np.concatenate([rng.normal(0, 0.5, 4),        # kappa free
                                 rng.normal(0, 0.5, 4),        # g free
                                 rng.normal(0, 0.2, 3),
                                 [rng.normal(0, 0.2)],
                                 [rng.uniform(1.0, 8.0), rng.uniform(0.2, 0.8)]])
        res = minimize(loss, x0, method='L-BFGS-B',
                       options=dict(maxiter=400, maxfun=4000))
        losses.append(float(res.fun))
        if best is None or res.fun < best.fun:
            best = res
    return best, losses


# =============================================================================
# FOLD BASIS AND STATE
# =============================================================================

def fold_basis(covs_inter_train):
    """V: eigenvectors of the mean trace-normalised training interictal state,
    descending eigenvalue order."""
    R = covs_inter_train / np.trace(covs_inter_train, axis1=1, axis2=2)[:, None, None]
    Rbar = R.mean(axis=0)
    w, V = np.linalg.eigh(Rbar)
    order = np.argsort(w)[::-1]
    return V[:, order], w[order]


def to_state(covs, V):
    """rho' = V^T (C/tr C) V, returned flat (N, 64), plus log tr C."""
    tr = np.trace(covs, axis1=1, axis2=2)
    R = covs / tr[:, None, None]
    Rp = np.einsum('ji,njk,kl->nil', V, R, V)
    return Rp.reshape(len(covs), -1), np.log(tr)


# =============================================================================
# ONE FOLD
# =============================================================================

def run_fold(args_tuple):
    """One LOSO fold. BLAS is pinned to a single thread per worker: with 22
    folds in flight, multithreaded BLAS inside each oversubscribes the box and
    made the run ~8x slower."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _run_fold(args_tuple)


def _run_fold(args_tuple):
    (test, subjects, cache, sel, seed, filter_positions, power_available) = args_tuple
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression

    tr = [s for s in subjects if s != test]
    Xte_idx, yte = sel[test]
    if len(np.unique(yte)) < 2:
        return None

    ytr = np.concatenate([sel[s][1] for s in tr])
    Ctr = np.concatenate([cache[s]['covs'][sel[s][0]] for s in tr])
    Cte = cache[test]['covs'][Xte_idx]

    # basis from TRAINING INTERICTAL only (zero-shot)
    V, spectrum = fold_basis(Ctr[ytr == 0])
    Rtr, ltr = to_state(Ctr, V)
    Rte, lte = to_state(Cte, V)

    out = dict(test=test, y=yte, spectrum=spectrum.tolist(), scores={}, settings=[],
               restarts=[], n_train=len(ytr))

    # ---- fitted gates: E/I A, E/I B, five generic filters -------------------
    for meth in METHODS_FITTED:
        # stable across processes: Python's hash() is salted per run,
        # which made the restart start-points (and the results) vary
        fit_seed = zlib.crc32(f'{test}|{seed}|{meth}'.encode()) % (2 ** 31)
        if meth.startswith('ei'):
            regime = meth[-1]
            best, losses = fit_gate(Rtr, ytr, regime, fit_seed)
            g, kappa, delta, c, alpha, beta = unpack(best.x, regime)
            K = build_K(g, kappa, delta, c, regime)
            A = expm(K)
            with np.errstate(invalid='ignore', divide='ignore'):
                stretch = np.sqrt((kappa + np.abs(g)) / (kappa - np.abs(g)))
            for k in range(N_UNITS):
                sep = bool(abs(g[k]) > kappa[k]) if regime == 'B' else False
                out['settings'].append(dict(
                    fold=test, seed=seed, regime=regime, unit=k + 1,
                    g=float(g[k]), kappa=float(kappa[k]), delta=float(delta[k]),
                    c=float(c), stretch=float(stretch[k]),
                    alpha=float(alpha), beta=float(beta),
                    train_loss=float(best.fun), norm_A=float(np.linalg.norm(A, 2)),
                    separating=sep))
        else:
            pos = filter_positions[int(meth[-1])]
            best, losses = fit_gate(Rtr, ytr, 'A', fit_seed, positions=pos)
            K = build_K_filter(best.x[:FILTER_ENTRIES], pos)
        for r, l in enumerate(losses):
            out['restarts'].append(dict(fold=test, seed=seed, method=meth,
                                        restart=r, final_loss=l))

        p_tr, p_te = gate_scores(K, Rtr), gate_scores(K, Rte)
        out['scores'][f'{meth}_shape'] = p_te
        if meth == 'ei_A':
            out['p_class_means'] = dict(
                train_class0=float(p_tr[ytr == 0].mean()),
                train_class1=float(p_tr[ytr == 1].mean()),
                test_class0=float(p_te[yte == 0].mean()),
                test_class1=float(p_te[yte == 1].mean()))
        # shape + power: logistic regression on (p, log tr C), fitted on train.
        # Skipped when the cache carries no power: log tr C constant makes this
        # identical to shape alone, and reporting it would be an empty number.
        if power_available:
            lr = LogisticRegression(max_iter=1000)
            lr.fit(np.column_stack([p_tr, ltr]), ytr)
            out['scores'][f'{meth}_shape_power'] = lr.predict_proba(
                np.column_stack([p_te, lte]))[:, 1]

    # ---- settings-free comparators -----------------------------------------
    if power_available:
        out['scores']['power'] = lte

    iu = np.triu_indices(N_CH)
    Ftr = Rtr.reshape(-1, N_CH, N_CH)[:, iu[0], iu[1]]
    Fte = Rte.reshape(-1, N_CH, N_CH)[:, iu[0], iu[1]]
    lda36 = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
    lda36.fit(Ftr, ytr)
    out['scores']['lda36'] = lda36.predict_proba(Fte)[:, 1]

    T1 = Rtr[ytr == 1].mean(axis=0)
    T0 = Rtr[ytr == 0].mean(axis=0)
    out['scores']['template'] = Rte @ (T1 - T0)

    return out


# =============================================================================
# STATISTICS  (same helpers as P2REV-02)
# =============================================================================

def auc_safe(y, s):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def bootstrap_auc_ci(y, s, n_boot=N_BOOT, seed=BOOT_SEED):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s, float)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    if len(i0) == 0 or len(i1) == 0:
        return None, None
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        b0 = rng.choice(i0, len(i0), replace=True)
        b1 = rng.choice(i1, len(i1), replace=True)
        yy = np.concatenate([np.zeros(len(b0)), np.ones(len(b1))])
        ss = np.concatenate([s[b0], s[b1]])
        vals[b] = 0.5 if len(np.unique(ss)) < 2 else roc_auc_score(yy, ss)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def boot_mean_ci(diffs, n_boot=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    d = np.asarray(diffs, float)
    means = [rng.choice(d, len(d), replace=True).mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_pratt(a, b):
    from scipy.stats import wilcoxon
    try:
        res = wilcoxon(a, b, zero_method='pratt', alternative='two-sided',
                       method='exact')
        return float(res.pvalue), 'exact'
    except Exception:
        res = wilcoxon(a, b, zero_method='pratt', alternative='two-sided',
                       method='approx')
        return float(res.pvalue), 'approx'


def pratt_rank_biserial(a, b):
    from scipy.stats import rankdata
    d = np.asarray(a, float) - np.asarray(b, float)
    ranks = rankdata(np.abs(d))
    wp, wm = float(ranks[d > 0].sum()), float(ranks[d < 0].sum())
    return (wp - wm) / (wp + wm) if (wp + wm) > 0 else 0.0


def cal(a):
    return None if a is None else max(a, 1 - a)


# =============================================================================
# GUARD: tangent-space LDA must reproduce P2REV-02 at seed 0
# =============================================================================

def verify_lda_bar(cache, subjects, select_windows):
    """Recompute tier3/lda/strict at seed 0 on these windows and compare with
    the stored P2REV-02 per-patient AUCs. Stop the run if they disagree."""
    import p2rev02_classical_rerun as p2
    log('\nGUARD: recomputing tangent-space LDA (strict, seed 0) on these windows')
    stored = {}
    for r in csv.DictReader(open(P2REV02_DIR / 'per_patient_auc.csv')):
        if (r['method'] == 'tier3' and r['classifier'] == 'lda'
                and r['labelling'] == 'strict' and r['seed'] == '0'):
            stored[r['patient']] = float(r['auc'])

    sel = {s: select_windows(cache[s], 'strict', 0) for s in subjects}
    rows, mism = [], []
    for test in subjects:
        tr = [s for s in subjects if s != test]
        Xte_idx, yte = sel[test]
        if len(np.unique(yte)) < 2:
            continue
        ytr = np.concatenate([sel[s][1] for s in tr])
        Ctr = np.concatenate([cache[s]['covs'][sel[s][0]] for s in tr])
        Cte = cache[test]['covs'][Xte_idx]
        Ftr, Fte = p2.tangent_features(Ctr, Cte)
        s = p2.run_fold_lda(Ftr, ytr, Fte)
        a = auc_safe(yte, s)
        rows.append((test, a, stored.get(test)))
        if stored.get(test) is None or abs(round(a, 4) - stored[test]) > LDA_MATCH_TOL:
            mism.append((test, a, stored.get(test)))

    mean_new = float(np.mean([a for _, a, _ in rows]))
    mean_old = float(np.mean([b for _, _, b in rows if b is not None]))
    log(f'  recomputed mean raw AUC {mean_new:.4f} | stored {mean_old:.4f} | '
        f'22 patients, mismatches {len(mism)}')
    for t, a, b in mism[:10]:
        log(f'    MISMATCH {t}: recomputed {a:.6f} vs stored {b}')
    return dict(ok=not mism, mean_recomputed=mean_new, mean_stored=mean_old,
                n_patients=len(rows), mismatches=[dict(patient=t, recomputed=a,
                                                       stored=b) for t, a, b in mism],
                per_patient={t: a for t, a, _ in rows})


def verify_krot_imaginary(cache, subjects, select_windows):
    """K_rot must conserve x^T Q x in regime A: eigenvalues purely imaginary."""
    rng = np.random.default_rng(94)
    kappa = softplus(rng.normal(0, 0.5, N_UNITS))
    g = GAIN_CAP * kappa * np.tanh(rng.normal(0, 0.5, N_UNITS))
    c = float(rng.normal(0, 0.3))
    Q = np.zeros((N_CH, N_CH))
    S = np.zeros((N_CH, N_CH))
    for k in range(N_UNITS):
        i = 2 * k
        Q[i:i + 2, i:i + 2] = [[kappa[k], -g[k]], [-g[k], kappa[k]]]
        w = kappa[k] ** 2 - g[k] ** 2
        S[i:i + 2, i:i + 2] = [[0.0, -w], [w, 0.0]]
    for i in range(0, 2 * (N_UNITS - 1), 2):
        S[i, i + 2] = -c
        S[i + 2, i] = c
    K_rot = np.linalg.solve(Q, S)
    ev = np.linalg.eigvals(K_rot)
    max_real = float(np.max(np.abs(ev.real)))
    # and the conservation law directly: K^T Q + Q K == 0
    resid = float(np.max(np.abs(K_rot.T @ Q + Q @ K_rot)))
    log(f'\nGUARD: regime-A K_rot eigenvalues, max |Re| = {max_real:.3e}; '
        f'max |K^T Q + Q K| = {resid:.3e}')
    return dict(max_abs_real_eigenvalue=max_real, conservation_residual=resid,
                ok=bool(max_real < 1e-10 and resid < 1e-10),
                kappa=kappa.tolist(), g=g.tolist(), c=c)


# =============================================================================
# MAIN
# =============================================================================

def main() -> int:
    t_run = time.time()
    ap = argparse.ArgumentParser(description='PROMPT 094 stage 1 E/I layer')
    ap.add_argument('--seeds', type=str, default=','.join(map(str, SEEDS)))
    ap.add_argument('--labellings', type=str, default=','.join(LABELLINGS))
    ap.add_argument('--jobs', type=int, default=-1)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',') if s != '']
    labellings = [s for s in args.labellings.split(',') if s]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    import p2rev02_classical_rerun as p2
    cache = {}
    for p in sorted((P2REV02_DIR / 'cache').glob('chb*.npz')):
        z = np.load(p, allow_pickle=True)
        cache[p.stem] = {k: z[k] for k in z.files}
    subjects = sorted(cache)
    log(f'loaded {len(subjects)} cached patients from {P2REV02_DIR / "cache"}')

    # ---- is a power feature present at all? --------------------------------
    tr_all = np.concatenate([np.trace(cache[s]['covs'], axis1=1, axis2=2)
                             for s in subjects])
    log_tr_sd = float(np.log(tr_all).std())
    power_available = bool(log_tr_sd > POWER_SD_MIN)
    guard_power = dict(
        power_available=power_available,
        log_tr_sd=log_tr_sd, tolerance=POWER_SD_MIN,
        trace_min=float(tr_all.min()), trace_max=float(tr_all.max()),
        n_windows=int(len(tr_all)),
        note=('log tr C is constant: every cached covariance is a correlation '
              'matrix (unit diagonal, tr C = 8) because P2REV-02 preprocessing '
              'z-scores each channel before forming the covariance. "Shape plus '
              'power" and "power alone" are not computable from this cache.'
              if not power_available else 'power feature present'))
    log(f"GUARD: power feature  log tr C sd = {log_tr_sd:.3e} over "
        f"{len(tr_all)} windows, trace in [{tr_all.min():.6f}, "
        f"{tr_all.max():.6f}] -> power_available = {power_available}")

    # ---- guards, before any layer is fitted --------------------------------
    guard_lda = verify_lda_bar(cache, subjects, p2.select_windows)
    if not guard_lda['ok']:
        log('\nSTOP: recomputed tangent-space LDA does not match P2REV-02 at seed 0.')
        with open(OUT_DIR / 'tests.json', 'w') as f:
            json.dump(dict(stopped='lda_guard_failed', guard_lda=guard_lda), f, indent=1)
        return 2
    guard_krot = verify_krot_imaginary(cache, subjects, p2.select_windows)

    # fixed generic-filter position patterns
    filter_positions = []
    for fi in range(N_FILTERS):
        rng = np.random.default_rng(1000 + fi)
        flat = rng.choice(N_CH * N_CH, FILTER_ENTRIES, replace=False)
        filter_positions.append(np.column_stack([flat // N_CH, flat % N_CH]))

    from joblib import Parallel, delayed
    auc_rows, settings_rows, restart_rows = [], [], []
    spectra, pclass = [], []

    for lab in labellings:
        for seed in seeds:
            t_s = time.time()
            sel = {s: p2.select_windows(cache[s], lab, seed) for s in subjects}
            jobs = [(test, subjects, cache, sel, seed, filter_positions,
                     power_available) for test in subjects]
            folds = Parallel(n_jobs=args.jobs, verbose=0, backend='loky')(
                delayed(run_fold)(j) for j in jobs)
            for fo in folds:
                if fo is None:
                    continue
                # labelling must travel with these rows: without it the
                # seed-0 aggregations below pool strict and preictal-inclusive
                # into one 44-fold sample, which is not what L3 declares.
                settings_rows.extend(dict(r, labelling=lab)
                                     for r in fo['settings'])
                restart_rows.extend(dict(r, labelling=lab)
                                    for r in fo['restarts'])
                spectra.append(dict(fold=fo['test'], seed=seed, labelling=lab,
                                    **{f'ev{i+1}': v for i, v in
                                       enumerate(fo['spectrum'])}))
                if 'p_class_means' in fo:
                    pclass.append(dict(fold=fo['test'], seed=seed, labelling=lab,
                                       **fo['p_class_means']))
                for meth, s in fo['scores'].items():
                    a = auc_safe(fo['y'], s)
                    if a is None:
                        continue
                    lo, hi = bootstrap_auc_ci(fo['y'], s)
                    variant = ('shape_power' if meth.endswith('_shape_power')
                               else 'shape' if meth.endswith('_shape') else 'na')
                    base = (meth.replace('_shape_power', '').replace('_shape', ''))
                    auc_rows.append(dict(patient=fo['test'], labelling=lab,
                                         method=base, variant=variant, seed=seed,
                                         auc=round(a, 4), ci_lo=round(lo, 4),
                                         ci_hi=round(hi, 4),
                                         auc_oracle=round(cal(a), 4)))
            log(f'  {lab:8s} seed {seed}: {len(folds)} folds '
                f'({time.time() - t_s:.0f}s)')

    # ---- write per-patient and overall -------------------------------------
    with open(OUT_DIR / 'per_patient_auc.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['patient', 'labelling', 'method',
                                          'variant', 'seed', 'auc', 'ci_lo',
                                          'ci_hi', 'auc_oracle'])
        w.writeheader()
        w.writerows(auc_rows)

    def mean_auc(lab, method, variant, seed=None, oracle=False):
        key = 'auc_oracle' if oracle else 'auc'
        v = [r[key] for r in auc_rows if r['labelling'] == lab
             and r['method'] == method and r['variant'] == variant
             and (seed is None or r['seed'] == seed)]
        return float(np.mean(v)) if v else float('nan')

    combos = sorted({(r['labelling'], r['method'], r['variant']) for r in auc_rows})
    ov_rows = []
    for lab, meth, var in combos:
        per_seed = [mean_auc(lab, meth, var, s) for s in seeds]
        per_seed = [v for v in per_seed if np.isfinite(v)]
        per_seed_o = [mean_auc(lab, meth, var, s, oracle=True) for s in seeds]
        per_seed_o = [v for v in per_seed_o if np.isfinite(v)]
        ov_rows.append(dict(labelling=lab, method=meth, variant=var,
                            mean_over_seeds=round(float(np.mean(per_seed)), 4),
                            sd_over_seeds=round(float(np.std(per_seed)), 4),
                            mean_oracle=round(float(np.mean(per_seed_o)), 4),
                            n_seeds=len(per_seed)))
    with open(OUT_DIR / 'overall_auc.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['labelling', 'method', 'variant',
                                          'mean_over_seeds', 'sd_over_seeds',
                                          'mean_oracle', 'n_seeds'])
        w.writeheader()
        w.writerows(ov_rows)

    with open(OUT_DIR / 'settings.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['fold', 'seed', 'labelling', 'regime',
                                          'unit', 'g',
                                          'kappa', 'delta', 'c', 'stretch',
                                          'alpha', 'beta', 'train_loss',
                                          'norm_A', 'separating'])
        w.writeheader()
        w.writerows(settings_rows)

    with open(OUT_DIR / 'restarts.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['fold', 'seed', 'labelling', 'method',
                                          'restart', 'final_loss'])
        w.writeheader()
        w.writerows(restart_rows)

    # ---- paired comparisons -------------------------------------------------
    def paired(lab, m1, v1, m2, v2, seed=0):
        d1 = {r['patient']: r['auc'] for r in auc_rows if r['labelling'] == lab
              and r['method'] == m1 and r['variant'] == v1 and r['seed'] == seed}
        d2 = {r['patient']: r['auc'] for r in auc_rows if r['labelling'] == lab
              and r['method'] == m2 and r['variant'] == v2 and r['seed'] == seed}
        common = sorted(set(d1) & set(d2))
        a = np.array([d1[p] for p in common])
        b = np.array([d2[p] for p in common])
        lo, hi = boot_mean_ci(a - b)
        pw, _ = wilcoxon_pratt(a, b)
        return dict(mean_diff=round(float((a - b).mean()), 4),
                    ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                    wilcoxon_p=round(pw, 4),
                    rank_biserial=round(pratt_rank_biserial(a, b), 4),
                    n=len(common))

    # mean of the five filters, per patient (the L1 comparator)
    def filter_mean_by_patient(lab, variant, seed=0):
        out = {}
        for r in auc_rows:
            if (r['labelling'] == lab and r['variant'] == variant
                    and r['seed'] == seed and r['method'].startswith('filter')):
                out.setdefault(r['patient'], []).append(r['auc'])
        return {k: float(np.mean(v)) for k, v in out.items()}

    paired_rows = []
    for lab in labellings:
        ei = {r['patient']: r['auc'] for r in auc_rows if r['labelling'] == lab
              and r['method'] == 'ei_A' and r['variant'] == 'shape' and r['seed'] == 0}
        fm = filter_mean_by_patient(lab, 'shape', 0)
        common = sorted(set(ei) & set(fm))
        a = np.array([ei[p] for p in common])
        b = np.array([fm[p] for p in common])
        lo, hi = boot_mean_ci(a - b)
        pw, _ = wilcoxon_pratt(a, b)
        l1_row = dict(comparison='ei_A_shape - mean(5 generic filters, shape)',
                      labelling=lab, mean_diff=round(float((a - b).mean()), 4),
                      ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                      wilcoxon_p=round(pw, 4),
                      rank_biserial=round(pratt_rank_biserial(a, b), 4), n=len(common))
        paired_rows.append(l1_row)
        comps = [('lda36', 'na', 'ei_A_shape - lda36'),
                 ('template', 'na', 'ei_A_shape - template')]
        if power_available:
            comps.append(('power', 'na', 'ei_A_shape - power'))
        for m2, v2, name in comps:
            paired_rows.append(dict(comparison=name, labelling=lab,
                                    **paired(lab, 'ei_A', 'shape', m2, v2)))
        if power_available:
            paired_rows.append(dict(comparison='ei_A_shape_power - power',
                                    labelling=lab,
                                    **paired(lab, 'ei_A', 'shape_power',
                                             'power', 'na')))
        paired_rows.append(dict(comparison='ei_B_shape - ei_A_shape', labelling=lab,
                                **paired(lab, 'ei_B', 'shape', 'ei_A', 'shape')))
    with open(OUT_DIR / 'paired_tests.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['comparison', 'labelling', 'mean_diff',
                                          'ci_lo', 'ci_hi', 'wilcoxon_p',
                                          'rank_biserial', 'n'])
        w.writeheader()
        w.writerows(paired_rows)

    # ---- L1, L2, L3 ---------------------------------------------------------
    lab0 = 'strict' if 'strict' in labellings else labellings[0]
    l1 = next(r for r in paired_rows
              if r['labelling'] == lab0 and r['comparison'].startswith('ei_A_shape - mean'))
    ei_shape_mean = mean_auc(lab0, 'ei_A', 'shape')
    filt_means = [mean_auc(lab0, f'filter{i}', 'shape') for i in range(N_FILTERS)]
    L1 = dict(statement='E/I layer A, shape only, exceeds the mean of the five '
                        'generic filters in mean raw AUC, with the 95 % CI of the '
                        'paired difference excluding zero',
              ei_A_shape_mean_auc=round(ei_shape_mean, 4),
              filter_means=[round(v, 4) for v in filt_means],
              filter_mean_of_means=round(float(np.mean(filt_means)), 4),
              paired_at_seed0=l1,
              exceeds=bool(ei_shape_mean > float(np.mean(filt_means))),
              ci_excludes_zero=bool(l1['ci_lo'] > 0 or l1['ci_hi'] < 0),
              pass_=bool(ei_shape_mean > float(np.mean(filt_means))
                         and (l1['ci_lo'] > 0 or l1['ci_hi'] < 0)))

    ei_sp = mean_auc(lab0, 'ei_A', 'shape_power')
    L2 = dict(statement='E/I layer A plus power is within 0.05 of 0.774 in mean raw AUC',
              bar=LDA_BAR, margin=L2_MARGIN, evaluable=power_available)
    if power_available:
        L2.update(ei_A_shape_power_mean_auc=round(ei_sp, 4),
                  gap=round(ei_sp - LDA_BAR, 4),
                  pass_=bool(abs(ei_sp - LDA_BAR) <= L2_MARGIN or ei_sp >= LDA_BAR))
    else:
        # Not evaluable as pre-declared: the permitted cache has no power
        # feature, so "plus power" cannot be formed. The shape-only number
        # against the same bar is reported instead, clearly labelled.
        L2.update(ei_A_shape_power_mean_auc=None, gap=None, pass_=None,
                  reason=guard_power['note'],
                  shape_only_mean_auc_not_L2=round(ei_shape_mean, 4),
                  shape_only_gap_not_L2=round(ei_shape_mean - LDA_BAR, 4),
                  shape_only_within_margin_not_L2=bool(
                      abs(ei_shape_mean - LDA_BAR) <= L2_MARGIN))

    cvs = {}
    for unit in range(1, N_UNITS + 1):
        for key in ('kappa', 'delta'):
            v = np.array([r[key] for r in settings_rows
                          if r['regime'] == 'A' and r['seed'] == 0
                          and r['labelling'] == lab0 and r['unit'] == unit])
            if len(v) == 0:
                continue
            m = float(np.mean(v))
            cvs[f'unit{unit}_{key}'] = dict(
                mean=round(m, 4), sd=round(float(np.std(v, ddof=1)), 4),
                cv=(round(float(np.std(v, ddof=1) / abs(m)), 4) if abs(m) > 1e-12
                    else None), n_folds=len(v))
    L3 = dict(statement='across the 22 folds, the learned kappa_k and delta_k of '
                        'each unit have a coefficient of variation below 0.5 at seed 0',
              labelling=lab0, threshold=L3_CV_MAX, per_setting=cvs,
              n_below=sum(1 for v in cvs.values()
                          if v['cv'] is not None and v['cv'] < L3_CV_MAX),
              n_total=len(cvs),
              pass_=all(v['cv'] is not None and v['cv'] < L3_CV_MAX
                        for v in cvs.values()))

    runtime = time.time() - t_run
    tests = dict(
        generated=datetime.now().isoformat(timespec='seconds'),
        expectation='Jim 2026-11-22: "with this setup, i\'m not sure it will beat '
                    'the LDA without further revision, it should beat the generic '
                    'filter." L1 predicted to pass; E/I not expected to exceed the '
                    'LDA bar; nothing stated about L2 or L3.',
        guard_lda=guard_lda, guard_krot=guard_krot, guard_power=guard_power,
        power_available=power_available,
        seeds=seeds, labellings=labellings, primary_labelling=lab0,
        n_restarts=N_RESTARTS, lda_bar=LDA_BAR,
        L1=L1, L2=L2, L3=L3,
        p_class_means=pclass[:22],
        runtime_s=round(runtime, 1))
    with open(OUT_DIR / 'tests.json', 'w') as f:
        json.dump(tests, f, indent=1)

    with open(OUT_DIR / 'spectra.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(spectra[0].keys()))
        w.writeheader()
        w.writerows(spectra)

    make_figures(auc_rows, settings_rows, lab0, seeds)
    write_summary(tests, ov_rows, paired_rows, auc_rows, settings_rows,
                  restart_rows, spectra, lab0, seeds)

    l2txt = ('NOT EVALUABLE (no power feature in the permitted cache)'
             if not power_available else ('PASS' if L2['pass_'] else 'FAIL'))
    log(f'\nL1 {"PASS" if L1["pass_"] else "FAIL"} | L2 {l2txt} | '
        f'L3 {"PASS" if L3["pass_"] else "FAIL"}')
    log(f'Done in {runtime:.0f}s. Outputs in {OUT_DIR}')
    return 0


# =============================================================================
# FIGURES
# =============================================================================

def make_figures(auc_rows, settings_rows, lab0, seeds):
    order = ['ei_A', 'ei_B', 'filter_mean', 'lda36', 'template', 'power']
    labels = ['E/I A\n(shape)', 'E/I B\n(shape)', 'generic\nfilters',
              'LDA on 36\nentries', 'template\noverlap', 'power\nalone']
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, meth in enumerate(order):
        if meth == 'filter_mean':
            byp = {}
            for r in auc_rows:
                if (r['labelling'] == lab0 and r['variant'] == 'shape'
                        and r['seed'] == 0 and r['method'].startswith('filter')):
                    byp.setdefault(r['patient'], []).append(r['auc'])
            v = [float(np.mean(x)) for x in byp.values()]
        else:
            var = 'shape' if meth.startswith('ei') else 'na'
            v = [r['auc'] for r in auc_rows if r['labelling'] == lab0
                 and r['method'] == meth and r['variant'] == var and r['seed'] == 0]
        if not v:
            continue
        rng = np.random.default_rng(94 + i)
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=28, alpha=0.8,
                   color='#0E93AB' if meth.startswith('ei') else '#6E7780',
                   edgecolor='white', linewidth=0.4, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [np.mean(v)] * 2, color='#1C2229', lw=1.8,
                zorder=4)
    ax.axhline(0.774, color='#B8720F', ls='--', lw=1.2, zorder=2)
    ax.annotate('tangent-space LDA bar 0.774', (5.45, 0.774), fontsize=8,
                color='#B8720F', va='bottom', ha='right')
    ax.axhline(0.5, color='#6E7780', lw=0.6, zorder=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel('per-patient raw AUC')
    ax.set_ylim(0.2, 1.0)
    ax.set_title(f'PROMPT 094 - stage 1 E/I layer vs comparators\n'
                 f'{lab0} labelling, seed 0, 22 LOSO folds; '
                 f'black bar = mean over patients', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'auc_by_method.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    srows = [r for r in settings_rows
             if r['seed'] == 0 and r['labelling'] == lab0 and r['regime'] == 'A']
    folds = sorted({r['fold'] for r in srows})
    for unit in range(1, N_UNITS + 1):
        kap = [next((r['kappa'] for r in srows
                     if r['fold'] == f and r['unit'] == unit), np.nan)
               for f in folds]
        del_ = [next((r['delta'] for r in srows
                      if r['fold'] == f and r['unit'] == unit), np.nan)
                for f in folds]
        axes[0].plot(range(len(folds)), kap, marker='o', ms=3, lw=0.9,
                     label=f'unit {unit}')
        axes[1].plot(range(len(folds)), del_, marker='o', ms=3, lw=0.9,
                     label=f'unit {unit}')
    for ax, name in zip(axes, [r'$\kappa_k$ (coupling)', r'$\delta_k$ (gain difference)']):
        ax.set_xticks(range(len(folds)))
        ax.set_xticklabels([f.replace('chb', '') for f in folds], fontsize=7)
        ax.set_xlabel('held-out fold')
        ax.set_ylabel(name)
        ax.legend(frameon=False, fontsize=7)
    axes[1].axhline(0, color='#6E7780', lw=0.6)
    fig.suptitle(f'PROMPT 094 - learned settings per fold, regime A, '
                 f'seed 0, {lab0} labelling', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'settings_by_fold.png', dpi=150)
    plt.close(fig)


# =============================================================================
# SUMMARY.md
# =============================================================================

def write_summary(tests, ov_rows, paired_rows, auc_rows, settings_rows,
                  restart_rows, spectra, lab0, seeds):
    L1, L2, L3 = tests['L1'], tests['L2'], tests['L3']
    L = []
    a = L.append

    def ov(meth, var, lab=lab0):
        r = next((x for x in ov_rows if x['labelling'] == lab
                  and x['method'] == meth and x['variant'] == var), None)
        return r

    a('# PROMPT 094 - Stage 1: does an E/I layer classify at 8 channels?')
    a('')
    a(f"**Generated:** {tests['generated'][:10]}")
    a('**Script:** `scripts/prompt094_ei_layer_stage1.py`')
    a('**Depends on:** P2REV-02 (cached covariances, sampling, the 0.774 bar)')
    a('')
    a('There is no research with data supporting the PN DNU so far. This is the '
      'first test of it as a classifier. Expectation on record (2026-11-22): the '
      'E/I layer should beat the generic filter; it was not expected to beat the '
      'tangent-space LDA without further revision.')
    a('')
    a(f"Conventions: 22 patients, leave-one-patient-out, windows and sampling "
      f"imported from P2REV-02 (`select_windows`), strict labelling primary and "
      f"preictal-inclusive secondary, {len(seeds)} seeds, per-patient AUC with "
      f"95 % stratified bootstrap (2000). Zero-shot throughout: the fold basis "
      f"$V$, the settings and $\\alpha, \\beta$ are fitted on training patients "
      f"only. A layer of four coupled E/I units acts on the state")
    a('')
    a('$$\\rho\' = V^{\\mathsf T}\\, \\frac{C}{\\operatorname{tr} C}\\, V$$')
    a('')
    a('with generator and gate')
    a('')
    a('$$K = Q^{-1} S + \\operatorname{diag}(\\delta_1, \\delta_1, \\ldots, '
      '\\delta_4, \\delta_4), \\qquad A = e^{K}$$')
    a('')
    a('and the score is the gate\'s success rate')
    a('')
    a('$$p = \\frac{\\operatorname{tr}\\!\\left(A\\,\\rho\'\\,A^{\\mathsf T}\\right)}'
      '{\\lVert A \\rVert_2^{\\,2}}$$')
    a('')
    a('---')
    a('')
    a('## Guards, before any layer was fitted')
    a('')
    g = tests['guard_lda']
    a(f"Tangent-space LDA recomputed on these windows at seed 0 (strict): mean raw "
      f"AUC {g['mean_recomputed']:.4f} against the stored P2REV-02 "
      f"{g['mean_stored']:.4f} over {g['n_patients']} patients, "
      f"{len(g['mismatches'])} per-patient mismatches. The windows are the same.")
    a('')
    k = tests['guard_krot']
    a(f"Regime-A $K_{{\\text{{rot}}}} = Q^{{-1}}S$ conserves $x^{{\\mathsf T}} Q x$: "
      f"largest $|\\operatorname{{Re}}\\lambda|$ = {k['max_abs_real_eigenvalue']:.2e}, "
      f"and $\\lVert K^{{\\mathsf T}}Q + QK \\rVert_\\infty$ = "
      f"{k['conservation_residual']:.2e}. Eigenvalues are purely imaginary to 1e-10.")
    a('')
    gp = tests['guard_power']
    if not gp['power_available']:
        a(f"**No power feature in the permitted data.** Every cached covariance is "
          f"a correlation matrix: unit diagonal, $\\operatorname{{tr}} C = 8$ for all "
          f"{gp['n_windows']} windows of all 22 patients "
          f"($\\mathrm{{sd}}(\\log\\operatorname{{tr}} C) = {gp['log_tr_sd']:.1e}$). "
          f"P2REV-02 z-scores each channel before forming the covariance, so absolute "
          f"power is destroyed before the cache is written. Design choice 3's "
          f"\"shape plus power\" and \"power alone\" are therefore not computable "
          f"here, and are not reported: the logistic regression on "
          f"$(p, \\log\\operatorname{{tr}} C)$ reduces exactly to $p$. Every "
          f"shape-only result below is unaffected.")
        a('')
    a('## Results')
    a('')
    a(f'Mean raw AUC over {len(seeds)} seeds, {lab0} labelling '
      '(oracle bound $\\max(\\mathrm{AUC}, 1-\\mathrm{AUC})$ in the last column):')
    a('')
    a('| method | variant | mean raw AUC | SD over seeds | mean oracle |')
    a('|---|---|---|---|---|')
    rows_order = [('ei_A', 'shape'), ('ei_A', 'shape_power'),
                  ('ei_B', 'shape'), ('ei_B', 'shape_power'),
                  ('lda36', 'na'), ('template', 'na'), ('power', 'na')]
    for meth, var in rows_order:
        r = ov(meth, var)
        if r:
            a(f"| {meth} | {var} | {r['mean_over_seeds']:.4f} | "
              f"{r['sd_over_seeds']:.4f} | {r['mean_oracle']:.4f} |")
    for i in range(N_FILTERS):
        r = ov(f'filter{i}', 'shape')
        if r:
            a(f"| generic filter {i} | shape | {r['mean_over_seeds']:.4f} | "
              f"{r['sd_over_seeds']:.4f} | {r['mean_oracle']:.4f} |")
    a(f"| **tangent-space LDA (P2REV-02 bar)** | - | **{tests['lda_bar']:.4f}** | "
      f"0.0085 | - |")
    a('')
    a('![AUC by method](figures/auc_by_method.png)')
    a('')
    a('## Verdict')
    a('')
    a(f"**L1 {'PASS' if L1['pass_'] else 'FAIL'}** - E/I layer A (shape only) "
      f"{L1['ei_A_shape_mean_auc']:.4f} against the five generic filters' mean "
      f"{L1['filter_mean_of_means']:.4f}; paired difference at seed 0 "
      f"{L1['paired_at_seed0']['mean_diff']:+.4f} "
      f"(95 % CI {L1['paired_at_seed0']['ci_lo']:+.4f} to "
      f"{L1['paired_at_seed0']['ci_hi']:+.4f}, Wilcoxon "
      f"$p = {L1['paired_at_seed0']['wilcoxon_p']:.4f}$).")
    a('')
    if L2.get('evaluable', True):
        a(f"**L2 {'PASS' if L2['pass_'] else 'FAIL'}** - E/I layer A plus power "
          f"{L2['ei_A_shape_power_mean_auc']:.4f} against the bar {L2['bar']:.3f}; "
          f"gap {L2['gap']:+.4f} (within 0.05 required).")
    else:
        a(f"**L2 NOT EVALUABLE** - \"E/I layer A plus power\" cannot be formed from "
          f"the permitted data: there is no power feature in the cache (see above). "
          f"For reference only, and *not* the pre-declared quantity: E/I layer A "
          f"shape-only reaches {L2['shape_only_mean_auc_not_L2']:.4f} against the bar "
          f"{L2['bar']:.3f}, a gap of {L2['shape_only_gap_not_L2']:+.4f}, which is "
          f"{'within' if L2['shape_only_within_margin_not_L2'] else 'outside'} the "
          f"0.05 margin L2 asked of the shape-plus-power number.")
    a('')
    a(f"**L3 {'PASS' if L3['pass_'] else 'FAIL'}** - {L3['n_below']} of "
      f"{L3['n_total']} learned $\\kappa_k$ / $\\delta_k$ have a coefficient of "
      f"variation below {L3['threshold']} across the 22 folds at seed 0.")
    a('')
    a('| setting | mean | SD | CV |')
    a('|---|---|---|---|')
    for key, v in L3['per_setting'].items():
        cvs = 'undefined (mean ~ 0)' if v['cv'] is None else f"{v['cv']:.3f}"
        a(f"| {key} | {v['mean']:+.4f} | {v['sd']:.4f} | {cvs} |")
    a('')
    a('![settings by fold](figures/settings_by_fold.png)')
    a('')
    a('## Paired comparisons (seed 0, primary labelling)')
    a('')
    a('| comparison | mean diff | 95 % CI | Wilcoxon p | rank-biserial |')
    a('|---|---|---|---|---|')
    for r in paired_rows:
        if r['labelling'] != lab0:
            continue
        a(f"| {r['comparison']} | {r['mean_diff']:+.4f} | "
          f"{r['ci_lo']:+.4f} to {r['ci_hi']:+.4f} | {r['wilcoxon_p']:.4f} | "
          f"{r['rank_biserial']:+.3f} |")
    a('')
    a('## Descriptive')
    a('')
    losses = {}
    for r in restart_rows:
        if r['seed'] == 0 and r['labelling'] == lab0:
            losses.setdefault(r['method'], []).append(r['final_loss'])
    a(f'Training loss across the 8 restarts (seed 0, {lab0} labelling, '
      f'all 22 folds pooled): '
      + '; '.join(f"{m} min {np.min(v):.4f} median {np.median(v):.4f} "
                  f"max {np.max(v):.4f}" for m, v in sorted(losses.items())) + '.')
    a('')
    sepB = [r for r in settings_rows if r['regime'] == 'B' and r['seed'] == 0
            and r['labelling'] == lab0]
    n_sep = sum(1 for r in sepB if r['separating'])
    a(f"Regime B: {n_sep} of {len(sepB)} unit-folds end up separating "
      f"($|g_k| > \\kappa_k$) at seed 0, {lab0} labelling.")
    a('')
    evs = np.array([[s[f'ev{i+1}'] for i in range(N_CH)] for s in spectra
                    if s['seed'] == 0 and s['labelling'] == lab0])
    if len(evs):
        a('Reference-state spectrum across folds (mean $\\pm$ SD of the eight '
          'eigenvalues of the fold reference state): '
          + ', '.join(f"{evs[:, i].mean():.3f}$\\pm${evs[:, i].std():.3f}"
                      for i in range(N_CH)) + '.')
    a('')
    pc = tests['p_class_means']
    if pc:
        a(f"Mean success rate $p$ of the E/I A gate on held-out windows: "
          f"class 0 {np.mean([x['test_class0'] for x in pc]):.4f}, "
          f"class 1 {np.mean([x['test_class1'] for x in pc]):.4f}.")
    a('')
    a(f"Runtime {tests['runtime_s']:.0f} s.")
    with open(OUT_DIR / 'SUMMARY.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    sys.exit(main())
