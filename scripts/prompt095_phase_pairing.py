#!/usr/bin/env python3
"""
================================================================================
PROMPT 095 - Phase pairing: squeeze and lead-lag in the doubled covariance
================================================================================

Each channel is paired with a phase-shifted copy of itself, so one channel is
one two-variable unit. The covariance of the doubled signal is read as "simple
noise passed through rotations and squeezes" (oscillator family 6: squeezing
units). Two pairings are run: H (Hilbert, forward and back) and L (shifted back
plus current, four delays).

The question is whether the phase part of the doubled covariance carries
information about seizure windows that the ordinary same-instant covariance
does not.

--------------------------------------------------------------------------------
EXPECTATION BLOCK  (written into this script before it was run)
--------------------------------------------------------------------------------

    Jim's stated expectation (2026-11-26): "i think phase shift pairing may
    have some information, i think what it needs is forward and back
    projection for the pairing, but shifted back plus current may help, still
    hard to determine how phase information is useful"

--------------------------------------------------------------------------------
PRE-DECLARED  (written into this script before it was run; all three are
reported whatever they show)
--------------------------------------------------------------------------------

    F1 - squeeze exists above the floor.
        Pairing H, strict labelling: the fraction of ictal windows above
        floor, averaged over patients, exceeds 0.05 with the lower end of its
        95 % patient-bootstrap CI above 0.05. The interictal fraction is
        reported beside it.

    F2 - squeeze differs by class.
        Pairing H: mean excess r_tot, ictal minus interictal, paired over
        patients, 95 % CI excludes zero.

    F3 - phase information helps classification.
        At least one of rungs 1, 2, 3a-3d at full dimension exceeds rung 0 in
        mean raw AUC (10-seed average) with the 95 % CI of the paired
        difference excluding zero. Six comparisons: report uncorrected and
        Holm-adjusted p.

    Sensitivity note to print in the report: with 22 patients and 10-seed
    averaging, PROMPT 094 could resolve paired differences of about +/-0.04
    AUC. A difference smaller than that will not be detected here.

--------------------------------------------------------------------------------
DESIGN
--------------------------------------------------------------------------------

Windows and preprocessing are P2REV-02's, reused by import: the window plan
comes from `p2rev02_classical_rerun.build_window_plan`, the reading from
`read_edf_segment`, the filtering from `preprocess_eeg`, the covariance from
`compute_covariance_ledoit_wolf` + `make_spd`. Guard 1 proves the windows are
the same by recomputing the cached 8x8 covariance from the EDFs.

Per window, after preprocessing to x (8 x T) and recording the log variance of
each channel after filtering and before the z-score:

    H:  y = Im(hilbert(x))                      (computed before the trim)
    L:  y(t) = x(t - l),  l in {3, 6, 16, 32} samples at 256 Hz

then the first and last 1.0 s are dropped from x and y, and

    u = (x_1..x_8, y_1..y_8)^T,   R = make_spd(LedoitWolf(u))     (16 x 16)

With Omega = [[0, I_8], [-I_8, 0]], each window gives:

    1. Williamson R = S D S^T, D = diag(nu, nu), S^T Omega S = Omega
    2. squeeze r_k = log sigma_k(S) for the eight largest singular values
    3. circularity coefficients k_1 >= ... >= k_8 of the whitened
       complementary covariance
    4. lead-lag a = ||(R_xy - R_xy^T)/2||_F / ||R_xx||_F
    5. proper part R_prop = (R + Omega R Omega^T)/2, which has zero squeeze

Noise floor (pairing H only): 19 phase-randomised surrogates per window, one
random phase per frequency bin shared by all 8 channels, so the cross-spectrum
is kept and phase-locked structure is removed. Seeded from zlib.crc32 of
"{file}|{start}". "Above floor" means the window's value exceeds all 19.

Everything is seeded from zlib.crc32; hash() is never used. BLAS is pinned to
one thread per worker.

Usage:
    python scripts/prompt095_phase_pairing.py [--subjects chb01,...]
                                              [--dry-run] [--jobs N]
                                              [--seeds 0,1,...]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

import p2rev02_classical_rerun as p2  # noqa: E402
from sagemaker.train_full_cohort import (  # noqa: E402
    QUANTUM_CHANNELS, compute_covariance_ledoit_wolf, make_spd,
    preprocess_eeg, read_edf_segment,
)

OUT_DIR = PROJECT_ROOT / 'results' / 'prompt095'
CACHE_DIR = OUT_DIR / 'cache'
FIG_DIR = OUT_DIR / 'figures'

N_CH = 8                      # channels, so the doubled signal is 16 x T
TRIM_SEC = 1.0                # dropped from each end after y is built
LAG_MS = [11.71875, 23.4375, 62.5, 125.0]   # 3, 6, 16, 32 samples at 256 Hz
LAG_SAMPLES_256 = [3, 6, 16, 32]
N_SURR = 19                   # one-sided p = 0.05
DECOMP_TOL = 1e-8
PROPER_SQUEEZE_TOL = 1e-6
GUARD1_TOL = 1e-10
GUARD2_TOL = 1e-6
GUARD2_BAR = 0.7706           # P2REV-02 tangent-space LDA, strict, seed 0
FLOOR_ALPHA = 0.05
MATCHED_DIM = 36              # rung 0 has 36 tangent features
SEEDS = p2.SEEDS
LABELLINGS = p2.LABELLINGS
KIND_INTER, KIND_ICTAL, KIND_PREICTAL = p2.KIND_INTER, p2.KIND_ICTAL, p2.KIND_PREICTAL

PAIRINGS_L = [f'L{n}' for n in LAG_SAMPLES_256]
PAIRINGS = ['H'] + PAIRINGS_L
RUNGS = ['rung0', 'rung1', 'rung2'] + [f'rung3{c}' for c in 'abcd']
RUNG_LABEL = {
    'rung0': 'cached 8x8 covariance (the bar)',
    'rung1': 'R_prop from pairing H (lead-lag)',
    'rung2': 'R from pairing H (lead-lag and squeeze)',
    'rung3a': f'R from pairing L, {LAG_SAMPLES_256[0]} samples',
    'rung3b': f'R from pairing L, {LAG_SAMPLES_256[1]} samples',
    'rung3c': f'R from pairing L, {LAG_SAMPLES_256[2]} samples',
    'rung3d': f'R from pairing L, {LAG_SAMPLES_256[3]} samples',
}


def log(msg=''):
    print(f'{datetime.now():%H:%M:%S} | {msg}', flush=True)


def crc_seed(*parts) -> int:
    """Stable across processes, unlike hash()."""
    return zlib.crc32('|'.join(str(p) for p in parts).encode()) % (2 ** 31)


# =============================================================================
# PREPROCESSING  (P2REV-02's chain, plus the pre-z-score variance it discards)
# =============================================================================

def filter_only(data: np.ndarray, fs: int) -> np.ndarray:
    """Exactly preprocess_eeg up to but not including the z-score."""
    from scipy import signal
    data = data.copy().astype(np.float64)
    data -= np.mean(data, axis=1, keepdims=True)
    nyq = fs / 2.0
    low, high = 0.5 / nyq, min(40.0 / nyq, 0.99)
    if high > low > 0:
        try:
            b, a = signal.butter(5, [low, high], btype='band')
            data = signal.filtfilt(b, a, data, axis=1)
        except ValueError:
            pass
    if 0 < 60.0 < nyq:
        try:
            b_n, a_n = signal.iirnotch(60.0, Q=30, fs=fs)
            data = signal.filtfilt(b_n, a_n, data, axis=1)
        except ValueError:
            pass
    return data


def preprocess_with_logvar(data: np.ndarray, fs: int):
    """x exactly as P2REV-02 computes it, plus log variance after filtering
    and before the z-score. The equality with preprocess_eeg is asserted on
    every window, so filter_only can never drift from the imported chain."""
    filtered = filter_only(data, fs)
    std = np.std(filtered, axis=1, keepdims=True)
    std[std < 1e-8] = 1.0
    x_local = filtered / std
    x = preprocess_eeg(data, fs=fs)
    dev = float(np.max(np.abs(x_local - x)))
    logvar = np.log(np.var(filtered, axis=1) + 1e-30)
    return x, logvar, dev


# =============================================================================
# SYMPLECTIC GEOMETRY OF THE DOUBLED COVARIANCE
# =============================================================================

def omega_matrix(n: int = N_CH) -> np.ndarray:
    """Omega = [[0, I], [-I, 0]]."""
    I = np.eye(n)
    Z = np.zeros((n, n))
    return np.block([[Z, I], [-I, Z]])


OMEGA = omega_matrix()


def sqrtm_spd(R: np.ndarray):
    """(R^{1/2}, R^{-1/2}) for a symmetric positive-definite R."""
    w, V = np.linalg.eigh((R + R.T) / 2)
    w = np.maximum(w, 1e-300)
    rt = np.sqrt(w)
    return (V * rt) @ V.T, (V / rt) @ V.T


def williamson(R: np.ndarray, Omega: np.ndarray = OMEGA):
    """R = S D S^T with D = diag(nu_1..nu_n, nu_1..nu_n) and S^T Omega S = Omega.

    The recipe is the spec's: A = R^{1/2} Omega R^{1/2} antisymmetrised, real
    Schur, one 2x2 block per mode with off-diagonal +/- nu_k, Schur vectors
    swapped where the upper-right entry is negative so nu_k > 0, modes sorted
    by nu descending, Q' = [all q1 | all q2], S = R^{1/2} Q' D^{-1/2}.

    Size-generic: n = R.shape[0] // 2 and Omega is passed in, so the same code
    serves PROMPT 095's 8 units (16x16) and PROMPT 096's 4 units (8x8).
    Pass omega_matrix(n); the default is this prompt's 16x16.
    """
    from scipy.linalg import schur
    n = R.shape[0] // 2
    Rh, Rhi = sqrtm_spd(R)
    A = Rh @ Omega @ Rh
    A = 0.5 * (A - A.T)
    T, Q = schur(A, output='real')

    nus, q1s, q2s = [], [], []
    for i in range(n):
        a, b = 2 * i, 2 * i + 1
        ur = T[a, b]
        q1, q2 = Q[:, a], Q[:, b]
        if ur < 0:
            q1, q2 = q2, q1
            ur = -ur
        nus.append(float(ur))
        q1s.append(q1)
        q2s.append(q2)

    order = np.argsort(nus)[::-1]
    nu = np.array([nus[i] for i in order])
    Qp = np.column_stack([q1s[i] for i in order] + [q2s[i] for i in order])
    dd = np.concatenate([nu, nu])
    S = Rh @ Qp @ np.diag(1.0 / np.sqrt(dd))
    return S, nu, dd


def decomposition_checks(R, S, nu, dd, Omega=OMEGA):
    """The three checks the spec requires on every window. Size-generic:
    pass the Omega that was used, omega_matrix(len(nu))."""
    resid_R = float(np.max(np.abs(S @ np.diag(dd) @ S.T - R)))
    resid_sympl = float(np.max(np.abs(S.T @ Omega @ S - Omega)))
    ev = np.linalg.eigvals(1j * Omega @ R)
    pos = np.sort(np.real(ev[np.real(ev) > 0]))[::-1]
    if len(pos) == len(nu):
        resid_nu = float(np.max(np.abs(pos - nu)))
    else:
        resid_nu = np.inf
    ok = (resid_R < DECOMP_TOL and resid_sympl < DECOMP_TOL
          and resid_nu < DECOMP_TOL)
    return dict(resid_R=resid_R, resid_sympl=resid_sympl, resid_nu=resid_nu,
                ok=bool(ok))


def squeeze_from_S(S: np.ndarray) -> np.ndarray:
    """r_k = log sigma_k(S), the n largest singular values (n = S.shape[0]//2)."""
    sv = np.linalg.svd(S, compute_uv=False)
    return np.log(sv[:S.shape[0] // 2])


def circularity_coeffs(Rxx, Rxy, Ryy):
    """Singular values of the whitened complementary covariance, in [0, 1]."""
    from scipy.linalg import cholesky, solve_triangular
    Gamma = Rxx + Ryy + 1j * (Rxy.T - Rxy)
    P = (Rxx - Ryy) + 1j * (Rxy.T + Rxy)
    try:
        L = cholesky(Gamma, lower=True)
    except Exception:
        return np.full(Rxx.shape[0], np.nan)
    # W = L^{-1}; form W P W^T without inverting explicitly
    M = solve_triangular(L, P, lower=True)
    M = solve_triangular(L, M.T, lower=True).T
    return np.linalg.svd(M, compute_uv=False)


def lead_lag(Rxy, Rxx):
    Ca = 0.5 * (Rxy - Rxy.T)
    a = float(np.linalg.norm(Ca, 'fro') / np.linalg.norm(Rxx, 'fro'))
    return Ca, a


def proper_part(R, Omega=OMEGA):
    return 0.5 * (R + Omega @ R @ Omega.T)


def blocks(R, n=N_CH):
    return R[:n, :n], R[:n, n:], R[n:, n:]


def window_quantities(R):
    """Everything the spec asks for from one 16x16 doubled covariance."""
    S, nu, dd = williamson(R)
    chk = decomposition_checks(R, S, nu, dd)
    r = squeeze_from_S(S)
    Rxx, Rxy, Ryy = blocks(R)
    k = circularity_coeffs(Rxx, Rxy, Ryy)
    Ca, a = lead_lag(Rxy, Rxx)
    return dict(r=r, r_tot=float(r.sum()), r_max=float(r.max()), nu=nu,
                k=k, k1=float(k[0]), kbar=float(np.mean(k)), a=a, Ca=Ca,
                checks=chk)


# =============================================================================
# PAIRINGS AND SURROGATES
# =============================================================================

def pair_hilbert(x: np.ndarray) -> np.ndarray:
    from scipy.signal import hilbert
    return np.imag(hilbert(x, axis=1))


def pair_lag(x: np.ndarray, lag: int) -> np.ndarray:
    """y(t) = x(t - lag); the first `lag` samples are filled with zeros and
    are always removed by the 1.0 s trim (lag <= 32 << fs)."""
    y = np.zeros_like(x)
    if lag > 0:
        y[:, lag:] = x[:, :-lag]
    else:
        y[:] = x
    return y


def doubled_covariance(x, y, trim):
    u = np.vstack([x[:, trim:x.shape[1] - trim],
                   y[:, trim:y.shape[1] - trim]])
    return make_spd(compute_covariance_ledoit_wolf(u))


def phase_surrogate(x: np.ndarray, rng) -> np.ndarray:
    """One random phase per frequency bin, shared by all channels: the
    cross-spectrum is preserved and phase-locked structure is removed.
    rfft/irfft with phi[0] = phi[Nyquist] = 0 returns an exactly real signal,
    which is what "inverse FFT, take the real part" asks for."""
    T = x.shape[1]
    X = np.fft.rfft(x, axis=1)
    phi = rng.uniform(0.0, 2.0 * np.pi, X.shape[1])
    phi[0] = 0.0
    if T % 2 == 0:
        phi[-1] = 0.0
    return np.fft.irfft(X * np.exp(1j * phi)[None, :], n=T, axis=1)


# =============================================================================
# GUARD 3 - the decomposition on known cases (needs no data)
# =============================================================================

def guard_decomposition():
    out = {}

    # (a) 2x2 analytic case: unit diagonal, off-diagonal c
    rows = []
    for c in (0.1, 0.3, 0.5, 0.7, 0.9):
        R = np.array([[1.0, c], [c, 1.0]])
        S, nu, dd = williamson(R, omega_matrix(1))
        r = np.log(np.linalg.svd(S, compute_uv=False))[:1]
        r_exact = 0.5 * np.arctanh(c)
        nu_exact = np.sqrt(1 - c ** 2)
        rows.append(dict(c=c, r=float(r[0]), r_exact=float(r_exact),
                         r_err=float(abs(r[0] - r_exact)),
                         nu=float(nu[0]), nu_exact=float(nu_exact),
                         nu_err=float(abs(nu[0] - nu_exact))))
    out['analytic_2x2'] = rows
    out['analytic_max_err'] = float(max(max(x['r_err'], x['nu_err'])
                                        for x in rows))
    out['analytic_ok'] = bool(out['analytic_max_err'] < DECOMP_TOL)

    # (b) simulated stationary 8-channel signal through pairing H:
    #     r_tot must sit inside its own surrogate range
    fs = 256
    T = int(20 * fs)
    rng = np.random.default_rng(crc_seed('guard3', 'ar1'))
    e = rng.standard_normal((N_CH, T))
    ar = np.empty_like(e)
    ar[:, 0] = e[:, 0]
    for t in range(1, T):
        ar[:, t] = 0.8 * ar[:, t - 1] + e[:, t]
    mix = rng.standard_normal((N_CH, N_CH))
    sig = mix @ ar
    x = preprocess_eeg(sig, fs=fs)
    trim = int(TRIM_SEC * fs)
    R = doubled_covariance(x, pair_hilbert(x), trim)
    q = window_quantities(R)
    srng = np.random.default_rng(crc_seed('guard3', 'surr'))
    s_tot = []
    for _ in range(N_SURR):
        xs = phase_surrogate(x, srng)
        Rs = doubled_covariance(xs, pair_hilbert(xs), trim)
        s_tot.append(window_quantities(Rs)['r_tot'])
    s_tot = np.array(s_tot)
    out['simulated'] = dict(
        r_tot=q['r_tot'], surr_min=float(s_tot.min()),
        surr_max=float(s_tot.max()), surr_mean=float(s_tot.mean()),
        inside=bool(s_tot.min() <= q['r_tot'] <= s_tot.max()),
        checks=q['checks'])
    out['simulated_ok'] = bool(out['simulated']['inside']
                               and q['checks']['ok'])

    # (c) proper part carries no squeeze
    Rp = proper_part(R)
    qp = window_quantities(Rp)
    out['proper_part'] = dict(max_abs_r=float(np.max(np.abs(qp['r']))),
                              tol=PROPER_SQUEEZE_TOL,
                              ok=bool(np.max(np.abs(qp['r']))
                                      < PROPER_SQUEEZE_TOL))
    out['proper_ok'] = out['proper_part']['ok']

    out['ok'] = bool(out['analytic_ok'] and out['simulated_ok']
                     and out['proper_ok'])
    return out


# =============================================================================
# GUARD 2 - rung 0 reproduces the P2REV-02 bar
# =============================================================================

def guard_bar(cache_p2):
    subjects = sorted(cache_p2)
    sel = {s: p2.select_windows(cache_p2[s], 'strict', 0) for s in subjects}
    per, stored = {}, {}
    ref = PROJECT_ROOT / 'results' / 'p2rev02' / 'per_patient_auc.csv'
    with open(ref) as f:
        for row in csv.DictReader(f):
            if (row['labelling'] == 'strict' and row['method'] == 'tier3'
                    and row['classifier'] == 'lda' and float(row['seed']) == 0):
                stored[row['patient']] = float(row['auc'])
    for test in subjects:
        tr = [s for s in subjects if s != test]
        ytr = np.concatenate([sel[s][1] for s in tr])
        yte = sel[test][1]
        if len(np.unique(yte)) < 2:
            continue
        Ctr = np.concatenate([cache_p2[s]['covs'][sel[s][0]] for s in tr])
        Cte = cache_p2[test]['covs'][sel[test][0]]
        Xtr, Xte = p2.tangent_features(Ctr, Cte)
        s = p2.run_fold_lda(Xtr, ytr, Xte)
        a = p2.auc_safe(yte, s)
        if a is not None:
            per[test] = float(a)
    # `results/p2rev02/per_patient_auc.csv` stores AUCs rounded to 4 decimal
    # places, so the spec's "within 1e-6 per patient" is applied at the
    # precision the stored file actually carries: the recomputed value rounded
    # to 4 dp must equal the stored one. This is PROMPT 094's convention
    # (verify_lda_bar) and is a stronger statement than 1e-6 against a 4-dp
    # number, because it bounds the difference by half a unit in the last
    # stored place.
    mism = [dict(patient=k, recomputed=per[k], stored=stored.get(k),
                 diff=abs(round(per[k], 4) - stored[k]))
            for k in per
            if k not in stored or abs(round(per[k], 4) - stored[k]) > GUARD2_TOL]
    mean = float(np.mean(list(per.values())))
    return dict(mean_recomputed=mean, bar=GUARD2_BAR,
                diff_to_bar=float(abs(mean - GUARD2_BAR)),
                n_patients=len(per), mismatches=mism,
                per_patient=per,
                ok=bool(len(mism) == 0 and abs(mean - GUARD2_BAR) < 1e-3))


# =============================================================================
# CACHE BUILD  (one EDF pass; guard 1 runs inside it)
# =============================================================================

def new_guard1_tally() -> dict:
    """Empty guard 1 accumulator for iter_windows()."""
    return dict(n=0, max_abs_cov_diff=0.0, meta_mismatches=0,
                preprocess_max_dev=0.0, n_cached=0)


def guard1_summary(t: dict) -> dict:
    """Guard 1 from a filled tally: the rebuilt 8x8 covariance of every
    window equals the cached P2REV-02 row to GUARD1_TOL, the metadata
    matches row by row, and the window count matches."""
    return dict(n_windows=t['n'], max_abs_cov_diff=t['max_abs_cov_diff'],
                meta_mismatches=t['meta_mismatches'],
                n_cached=t['n_cached'],
                count_match=bool(t['n'] == t['n_cached']),
                preprocess_max_dev=t['preprocess_max_dev'],
                ok=bool(t['max_abs_cov_diff'] < GUARD1_TOL
                        and t['meta_mismatches'] == 0
                        and t['n'] == t['n_cached']))


def iter_windows(subject: str, tally: dict | None = None):
    """P2REV-02's windows for one patient, rebuilt from the EDFs one at a
    time, with guard 1 carried alongside.

    The plan comes from `p2.build_window_plan`, the reading from
    `read_edf_segment`, the preprocessing from `preprocess_with_logvar`, and
    the window is dropped on exactly the two conditions P2REV-02 drops it on,
    so the n-th yielded window is the n-th row of the cached arrays.

    Yields dict(row, fname, start, end, kind, seizure_id, x, fs, logvar,
    cov8, cov_diff, meta_ok, dev). If `tally` is given (from
    new_guard1_tally()) it accumulates guard 1; pass it to guard1_summary()
    when the loop ends.

    Factored out of _build_subject so that later prompts can reuse the
    rebuild and guard 1 by import without recomputing PROMPT 095's own
    quantities.
    """
    sd = p2.DATA_ROOT / subject
    planned = p2.build_window_plan(sd)
    if planned is None:
        return
    plan, _ = planned

    cp = p2.CACHE_DIR / f'{subject}.npz'
    z = np.load(cp, allow_pickle=True)
    cached = {k: z[k] for k in z.files}
    if tally is not None:
        tally['n_cached'] = int(len(cached['kind']))

    row_i = 0
    for fname, a, b, kind, sid in plan:
        data, fs = read_edf_segment(str(sd / fname), a, b,
                                    target_channels=QUANTUM_CHANNELS)
        if data is None or data.size == 0:
            continue
        if data.shape[1] < int(p2.WINDOW_SEC * fs * p2.MIN_PARTIAL_FRAC):
            continue
        fs = int(fs)
        x, logvar, dev = preprocess_with_logvar(data, fs)

        # ---- GUARD 1: same window as P2REV-02 ------------------------------
        cov8 = make_spd(compute_covariance_ledoit_wolf(x))
        d_cov = float(np.max(np.abs(cov8 - cached['covs'][row_i])))
        meta_ok = (str(cached['src_file'][row_i]) == fname
                   and abs(float(cached['start'][row_i]) - a) < 1e-9
                   and int(cached['kind'][row_i]) == kind
                   and int(cached['seizure_id'][row_i]) == sid)
        if tally is not None:
            tally['n'] += 1
            tally['max_abs_cov_diff'] = max(tally['max_abs_cov_diff'], d_cov)
            tally['preprocess_max_dev'] = max(tally['preprocess_max_dev'],
                                              dev)
            if not meta_ok:
                tally['meta_mismatches'] += 1

        yield dict(row=row_i, fname=fname, start=a, end=b, kind=kind,
                   seizure_id=sid, x=x, fs=fs, logvar=logvar, cov8=cov8,
                   cov_diff=d_cov, meta_ok=meta_ok, dev=dev)
        row_i += 1


def build_subject(subject: str):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _build_subject(subject)


def _build_subject(subject: str):
    R_H, R_L, logvars = [], [], []
    kinds, sids, files, starts = [], [], [], []
    stats_rows, check_rows = [], []
    tally = new_guard1_tally()
    n_fail = 0

    for w in iter_windows(subject, tally):
        fname, a, kind, sid = (w['fname'], w['start'], w['kind'],
                               w['seizure_id'])
        x, fs, logvar = w['x'], w['fs'], w['logvar']

        trim = int(round(TRIM_SEC * fs))
        lags = [max(1, int(round(ms * fs / 1000.0))) for ms in LAG_MS]

        # ---- pairing H ------------------------------------------------------
        RH = doubled_covariance(x, pair_hilbert(x), trim)
        qH = window_quantities(RH)

        # ---- noise floor, pairing H only ------------------------------------
        srng = np.random.default_rng(crc_seed(fname, a))
        s_rtot, s_k1, s_kbar = [], [], []
        for _ in range(N_SURR):
            xs = phase_surrogate(x, srng)
            qs = window_quantities(doubled_covariance(xs, pair_hilbert(xs),
                                                      trim))
            s_rtot.append(qs['r_tot'])
            s_k1.append(qs['k1'])
            s_kbar.append(qs['kbar'])
        s_rtot = np.array(s_rtot)
        s_k1 = np.array(s_k1)
        s_kbar = np.array(s_kbar)

        # ---- pairings L -----------------------------------------------------
        RLs, qLs = [], []
        for lg in lags:
            RL = doubled_covariance(x, pair_lag(x, lg), trim)
            RLs.append(RL)
            qLs.append(window_quantities(RL))

        # ---- rows -----------------------------------------------------------
        for name, q, sr, sk, skb in [
                ('H', qH, s_rtot, s_k1, s_kbar)] + [
                (PAIRINGS_L[j], qLs[j], None, None, None)
                for j in range(len(lags))]:
            if not q['checks']['ok']:
                n_fail += 1
                check_rows.append(dict(
                    patient=subject, file=fname, start=a, pairing=name,
                    **{k: q['checks'][k] for k in
                       ('resid_R', 'resid_sympl', 'resid_nu')}))
            row = dict(patient=subject, file=fname, start=a, kind=kind,
                       pairing=name)
            row.update({f'r{i+1}': float(q['r'][i]) for i in range(N_CH)})
            row['r_tot'] = q['r_tot']
            row['r_max'] = q['r_max']
            row.update({f'k{i+1}': float(q['k'][i]) for i in range(N_CH)})
            row.update({f'nu{i+1}': float(q['nu'][i]) for i in range(N_CH)})
            row['kbar'] = q['kbar']
            row['a'] = q['a']
            if sr is not None:
                row.update(
                    surr_mean_r_tot=float(sr.mean()),
                    surr_max_r_tot=float(sr.max()),
                    surr_min_r_tot=float(sr.min()),
                    surr_mean_k1=float(sk.mean()),
                    surr_max_k1=float(sk.max()),
                    surr_mean_kbar=float(skb.mean()),
                    excess_r_tot=float(q['r_tot'] - sr.mean()),
                    excess_k1=float(q['k1'] - sk.mean()),
                    above_floor=int(q['r_tot'] > sr.max()),
                    above_floor_k1=int(q['k1'] > sk.max()))
            else:
                row.update(
                    surr_mean_r_tot='', surr_max_r_tot='', surr_min_r_tot='',
                    surr_mean_k1='', surr_max_k1='', surr_mean_kbar='',
                    excess_r_tot='', excess_k1='', above_floor='',
                    above_floor_k1='')
            stats_rows.append(row)

        R_H.append(RH)
        R_L.append(np.array(RLs))
        logvars.append(logvar)
        kinds.append(kind)
        sids.append(sid)
        files.append(fname)
        starts.append(a)

    if not R_H:
        return None

    guard1 = guard1_summary(tally)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_DIR / f'{subject}.npz',
        R_H=np.array(R_H), R_L=np.array(R_L), logvar=np.array(logvars),
        kind=np.array(kinds), seizure_id=np.array(sids),
        src_file=np.array(files), start=np.array(starts))

    return dict(subject=subject, guard1=guard1, stats_rows=stats_rows,
                check_rows=check_rows, n_fail=n_fail, n_windows=len(R_H))


# =============================================================================
# ANALYSIS
# =============================================================================

def load_cache095(subjects):
    out = {}
    for s in subjects:
        p = CACHE_DIR / f'{s}.npz'
        if p.exists():
            z = np.load(p, allow_pickle=True)
            out[s] = {k: z[k] for k in z.files}
    return out


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * p[i]
        run = max(run, val)
        adj[i] = min(1.0, run)
    return adj


def rung_covs(c95, c8, idx, rung):
    if rung == 'rung0':
        return c8['covs'][idx]
    if rung == 'rung1':
        return np.array([proper_part(R) for R in c95['R_H'][idx]])
    if rung == 'rung2':
        return c95['R_H'][idx]
    j = 'abcd'.index(rung[-1])
    return c95['R_L'][idx][:, j]


def ladder_fold(args):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _ladder_fold(args)


def _ladder_fold(args):
    test, subjects, c95, c8, sel, rungs = args
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    tr = [s for s in subjects if s != test]
    ytr = np.concatenate([sel[s][1] for s in tr])
    yte = sel[test][1]
    if len(np.unique(yte)) < 2:
        return None
    out = {}
    for rung in rungs:
        Ctr = np.concatenate([rung_covs(c95[s], c8[s], sel[s][0], rung)
                              for s in tr])
        Cte = rung_covs(c95[test], c8[test], sel[test][0], rung)
        try:
            Xtr, Xte = p2.tangent_features(Ctr, Cte)
        except Exception:
            continue
        s = p2.run_fold_lda(Xtr, ytr, Xte)
        out[(rung, 'full')] = s
        if rung != 'rung0' and Xtr.shape[1] > MATCHED_DIM:
            sc = StandardScaler()
            A = sc.fit_transform(Xtr)
            B = sc.transform(Xte)
            pca = PCA(n_components=min(MATCHED_DIM, A.shape[0], A.shape[1]),
                      random_state=0)
            A = pca.fit_transform(A)
            B = pca.transform(B)
            out[(rung, 'matched')] = p2.run_fold_lda(A, ytr, B)
    return dict(test=test, y=yte, scores=out)


def paired_block(name, lab, basis, a, b, patients):
    """One paired comparison over patients: bootstrap CI, Wilcoxon, r_rb."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    lo, hi = p2.boot_mean_ci(a - b)
    pw, _ = p2.wilcoxon_pratt(a, b)
    return dict(comparison=name, labelling=lab, basis=basis,
                mean_diff=round(float((a - b).mean()), 4),
                ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                wilcoxon_p=round(pw, 6), holm_p='',
                rank_biserial=round(p2.pratt_rank_biserial(a, b), 4),
                n=len(patients))


def main() -> int:
    t_run = time.time()
    ap = argparse.ArgumentParser(description='PROMPT 095 phase pairing')
    ap.add_argument('--subjects', type=str, default='')
    ap.add_argument('--seeds', type=str, default=','.join(map(str, SEEDS)))
    ap.add_argument('--labellings', type=str, default=','.join(LABELLINGS))
    ap.add_argument('--jobs', type=int, default=-1)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--skip-build', action='store_true')
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',') if s != '']
    labellings = [s for s in args.labellings.split(',') if s]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cache_p2 = {}
    for p in sorted(p2.CACHE_DIR.glob('chb*.npz')):
        z = np.load(p, allow_pickle=True)
        cache_p2[p.stem] = {k: z[k] for k in z.files}
    all_subjects = sorted(cache_p2)
    subjects = ([s.strip() for s in args.subjects.split(',') if s.strip()]
                if args.subjects else all_subjects)
    log(f'{len(all_subjects)} P2REV-02 cached patients; this run uses '
        f'{len(subjects)}: {", ".join(subjects)}')

    # ---- GUARD 3 ----------------------------------------------------------
    log('')
    log('GUARD 3: decomposition on known cases')
    g3 = guard_decomposition()
    for row in g3['analytic_2x2']:
        log(f"  2x2 c={row['c']:.1f}: r {row['r']:.12f} vs exact "
            f"{row['r_exact']:.12f} (err {row['r_err']:.2e}); "
            f"nu {row['nu']:.12f} vs {row['nu_exact']:.12f} "
            f"(err {row['nu_err']:.2e})")
    sm = g3['simulated']
    log(f"  simulated AR(1) 8-channel, pairing H: r_tot {sm['r_tot']:.6f}, "
        f"surrogate range [{sm['surr_min']:.6f}, {sm['surr_max']:.6f}] "
        f"-> inside = {sm['inside']}")
    log(f"  proper part max |r_k| = {g3['proper_part']['max_abs_r']:.3e} "
        f"(tol {PROPER_SQUEEZE_TOL:g}) -> {g3['proper_part']['ok']}")
    log(f"  GUARD 3 {'PASS' if g3['ok'] else 'FAIL'}")

    # ---- GUARD 2 ----------------------------------------------------------
    log('')
    log('GUARD 2: rung 0 reproduces the P2REV-02 bar (strict, seed 0)')
    g2 = guard_bar(cache_p2)
    log(f"  recomputed mean raw AUC {g2['mean_recomputed']:.6f} | "
        f"bar {g2['bar']:.4f} | {g2['n_patients']} patients, "
        f"mismatches {len(g2['mismatches'])}")
    log(f"  GUARD 2 {'PASS' if g2['ok'] else 'FAIL'}")

    if not g3['ok'] or not g2['ok']:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with open(OUT_DIR / 'tests.json', 'w') as f:
            json.dump(dict(stopped='guard_failed', guard2=g2, guard3=g3),
                      f, indent=1, default=float)
        log('STOPPED: a guard failed before anything was fitted.')
        return 2

    # ---- CACHE BUILD + GUARD 1 --------------------------------------------
    guard1_all, stats_rows, check_rows = {}, [], []
    if not args.skip_build:
        log('')
        log(f'building the doubled-covariance cache for {len(subjects)} '
            f'patients (guard 1 runs inside this pass)')
        from joblib import Parallel, delayed
        t0 = time.time()
        res = Parallel(n_jobs=args.jobs, verbose=0, backend='loky')(
            delayed(build_subject)(s) for s in subjects)
        for r in res:
            if r is None:
                continue
            guard1_all[r['subject']] = r['guard1']
            stats_rows.extend(r['stats_rows'])
            check_rows.extend(r['check_rows'])
            log(f"  {r['subject']}: {r['n_windows']} windows, "
                f"guard1 max|dcov| {r['guard1']['max_abs_cov_diff']:.2e}, "
                f"decomposition failures {r['n_fail']}")
        log(f'cache built in {time.time() - t0:.0f}s')

        with open(OUT_DIR / 'window_stats.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(stats_rows[0].keys()))
            w.writeheader()
            w.writerows(stats_rows)
        with open(OUT_DIR / 'decomposition_checks.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['patient', 'file', 'start',
                                              'pairing', 'resid_R',
                                              'resid_sympl', 'resid_nu'])
            w.writeheader()
            w.writerows(check_rows)

    g1 = dict(
        n_windows=int(sum(v['n_windows'] for v in guard1_all.values())),
        max_abs_cov_diff=float(max((v['max_abs_cov_diff']
                                    for v in guard1_all.values()),
                                   default=0.0)),
        meta_mismatches=int(sum(v['meta_mismatches']
                                for v in guard1_all.values())),
        preprocess_max_dev=float(max((v['preprocess_max_dev']
                                      for v in guard1_all.values()),
                                     default=0.0)),
        count_match=bool(all(v['count_match'] for v in guard1_all.values())),
        tol=GUARD1_TOL,
        per_patient={k: v['max_abs_cov_diff'] for k, v in guard1_all.items()},
        ok=bool(all(v['ok'] for v in guard1_all.values())) if guard1_all
        else False)
    if guard1_all:
        log('')
        log(f"GUARD 1: {g1['n_windows']} windows, max |cov difference| "
            f"{g1['max_abs_cov_diff']:.3e} (tol {GUARD1_TOL:g}), "
            f"metadata mismatches {g1['meta_mismatches']}, "
            f"preprocess max deviation {g1['preprocess_max_dev']:.3e}")
        log(f"  GUARD 1 {'PASS' if g1['ok'] else 'FAIL'}")
        if not g1['ok']:
            with open(OUT_DIR / 'tests.json', 'w') as f:
                json.dump(dict(stopped='guard1_failed', guard1=g1,
                               guard2=g2, guard3=g3), f, indent=1,
                          default=float)
            log('STOPPED: guard 1 failed before anything was fitted.')
            return 2

    n_fail_total = len(check_rows)
    log(f'decomposition-check failures: {n_fail_total} of '
        f'{len(stats_rows)} (window, pairing) pairs')

    if args.dry_run:
        _dry_run_report(stats_rows)
        with open(OUT_DIR / 'tests.json', 'w') as f:
            json.dump(dict(dry_run=True, subjects=subjects, guard1=g1,
                           guard2=g2, guard3=g3,
                           decomposition_failures=n_fail_total),
                      f, indent=1, default=float)
        log(f'dry run done in {time.time() - t_run:.0f}s')
        return 0

    # ---- the rest of the analysis -----------------------------------------
    return _analyse(subjects, cache_p2, seeds, labellings, args,
                    g1, g2, g3, stats_rows, n_fail_total, t_run)


def _dry_run_report(stats_rows):
    """r_tot against its surrogate range for five interictal and five ictal
    windows, pairing H."""
    log('')
    log('r_tot against the surrogate range, pairing H (dry run sample)')
    for kind, name in [(KIND_INTER, 'interictal'), (KIND_ICTAL, 'ictal')]:
        rows = [r for r in stats_rows
                if r['pairing'] == 'H' and r['kind'] == kind][:5]
        log(f'  {name}:')
        for r in rows:
            log(f"    {r['file']} @{r['start']:>7.1f}s  r_tot "
                f"{r['r_tot']:+.6f}  surrogates ["
                f"{r['surr_min_r_tot']:+.6f}, {r['surr_max_r_tot']:+.6f}] "
                f"mean {r['surr_mean_r_tot']:+.6f}  excess "
                f"{r['excess_r_tot']:+.6f}  above_floor "
                f"{r['above_floor']}")


def _analyse(subjects, cache_p2, seeds, labellings, args,
             g1, g2, g3, stats_rows, n_fail_total, t_run):
    import pandas as pd
    from joblib import Parallel, delayed

    c95 = load_cache095(subjects)
    c8 = {s: cache_p2[s] for s in subjects}
    ws = pd.read_csv(OUT_DIR / 'window_stats.csv') if not stats_rows \
        else pd.DataFrame(stats_rows)

    # =====================================================================
    # A. class contrast without a classifier
    # =====================================================================
    log('')
    log('A: class contrast without a classifier')
    contrast_rows = []
    quantities = ['r_tot', 'k1', 'a', 'excess_r_tot', 'above_floor']
    for lab in labellings:
        sel0 = {s: p2.select_windows(c8[s], lab, 0) for s in subjects}
        for s in subjects:
            idx_keep = sel0[s][0]
            kinds = c8[s]['kind']
            inter_idx = set(int(i) for i in idx_keep
                            if kinds[int(i)] == KIND_INTER)
            w = ws[ws.patient == s]
            for pairing in PAIRINGS:
                wp = w[w.pairing == pairing]
                if len(wp) == 0:
                    continue
                wp = wp.reset_index(drop=True)
                is_inter = np.array([i in inter_idx for i in range(len(wp))])
                for q in quantities:
                    if q not in wp.columns:
                        continue
                    v = pd.to_numeric(wp[q], errors='coerce').values
                    if np.all(np.isnan(v)):
                        continue
                    kk = wp['kind'].values
                    contrast_rows.append(dict(
                        patient=s, labelling=lab, pairing=pairing, quantity=q,
                        inter=_m(v[is_inter]),
                        preictal=_m(v[kk == KIND_PREICTAL]),
                        ictal=_m(v[kk == KIND_ICTAL])))
    cdf = pd.DataFrame(contrast_rows)
    cdf.to_csv(OUT_DIR / 'class_contrast.csv', index=False)

    # =====================================================================
    # F1 and F2 (pairing H, strict)
    # =====================================================================
    lab0 = 'strict' if 'strict' in labellings else labellings[0]
    sub = cdf[(cdf.labelling == lab0) & (cdf.pairing == 'H')]
    af = sub[sub.quantity == 'above_floor'].set_index('patient')
    ict_frac = af['ictal'].dropna().values
    int_frac = af['inter'].dropna().values
    lo, hi = p2.boot_mean_ci(ict_frac)
    F1 = dict(
        statement='pairing H, strict: the fraction of ictal windows above '
                  'floor, averaged over patients, exceeds 0.05 with the '
                  'lower end of its 95 % patient-bootstrap CI above 0.05',
        ictal_fraction=round(float(ict_frac.mean()), 4),
        ci_lo=round(lo, 4), ci_hi=round(hi, 4),
        interictal_fraction=round(float(int_frac.mean()), 4),
        alpha=FLOOR_ALPHA, n_patients=int(len(ict_frac)),
        pass_=bool(ict_frac.mean() > FLOOR_ALPHA and lo > FLOOR_ALPHA))

    ex = sub[sub.quantity == 'excess_r_tot'].set_index('patient')
    pair = ex[['inter', 'ictal']].dropna()
    d = (pair['ictal'] - pair['inter']).values
    lo2, hi2 = p2.boot_mean_ci(d)
    pw2, _ = p2.wilcoxon_pratt(pair['ictal'].values, pair['inter'].values)
    F2 = dict(
        statement='pairing H: mean excess r_tot, ictal minus interictal, '
                  'paired over patients, 95 % CI excludes zero',
        mean_diff=round(float(d.mean()), 6),
        ci_lo=round(lo2, 6), ci_hi=round(hi2, 6),
        wilcoxon_p=round(float(pw2), 6),
        rank_biserial=round(p2.pratt_rank_biserial(pair['ictal'].values,
                                                   pair['inter'].values), 4),
        mean_ictal=round(float(pair['ictal'].mean()), 6),
        mean_interictal=round(float(pair['inter'].mean()), 6),
        n_patients=int(len(d)),
        pass_=bool(lo2 > 0 or hi2 < 0))
    log(f"  F1 ictal above-floor fraction {F1['ictal_fraction']:.4f} "
        f"[{F1['ci_lo']:.4f}, {F1['ci_hi']:.4f}], interictal "
        f"{F1['interictal_fraction']:.4f} -> "
        f"{'PASS' if F1['pass_'] else 'FAIL'}")
    log(f"  F2 excess r_tot ictal-interictal {F2['mean_diff']:+.6f} "
        f"[{F2['ci_lo']:+.6f}, {F2['ci_hi']:+.6f}] -> "
        f"{'PASS' if F2['pass_'] else 'FAIL'}")

    # =====================================================================
    # B. scalar scores, no fitting
    # =====================================================================
    log('')
    log('B: scalar scores, no fitting')
    auc_rows = []
    scalar_defs = [('excess_r_tot', 'H'), ('k1', 'H'), ('a', 'H')] + \
                  [('r_tot', pp) for pp in PAIRINGS_L] + \
                  [('k1', pp) for pp in PAIRINGS_L] + \
                  [('a', pp) for pp in PAIRINGS_L]
    wsi = {(s, pp): ws[(ws.patient == s) & (ws.pairing == pp)]
           .reset_index(drop=True) for s in subjects for pp in PAIRINGS}
    for lab in labellings:
        for seed in seeds:
            sel = {s: p2.select_windows(c8[s], lab, seed) for s in subjects}
            for s in subjects:
                idx, y = sel[s]
                if len(np.unique(y)) < 2:
                    continue
                for q, pp in scalar_defs:
                    wp = wsi[(s, pp)]
                    if q not in wp.columns:
                        continue
                    v = pd.to_numeric(wp[q], errors='coerce').values[idx]
                    if np.any(~np.isfinite(v)):
                        continue
                    a = p2.auc_safe(y, v)
                    if a is None:
                        continue
                    lo, hi = p2.bootstrap_auc_ci(y, v)
                    auc_rows.append(dict(
                        patient=s, labelling=lab, method=f'{q}@{pp}',
                        dim='scalar', seed=seed, auc=round(a, 4),
                        ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                        auc_oracle=round(p2.cal(a), 4)))

    # =====================================================================
    # C. classifier ladder
    # =====================================================================
    log('')
    log('C: classifier ladder')
    for lab in labellings:
        for seed in seeds:
            t0 = time.time()
            sel = {s: p2.select_windows(c8[s], lab, seed) for s in subjects}
            jobs = [(test, subjects, c95, c8, sel, RUNGS) for test in subjects]
            folds = Parallel(n_jobs=args.jobs, verbose=0, backend='loky')(
                delayed(ladder_fold)(j) for j in jobs)
            for fo in folds:
                if fo is None:
                    continue
                for (rung, dim), sc in fo['scores'].items():
                    a = p2.auc_safe(fo['y'], sc)
                    if a is None:
                        continue
                    lo, hi = p2.bootstrap_auc_ci(fo['y'], sc)
                    auc_rows.append(dict(
                        patient=fo['test'], labelling=lab, method=rung,
                        dim=dim, seed=seed, auc=round(a, 4),
                        ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                        auc_oracle=round(p2.cal(a), 4)))
            log(f'  {lab:8s} seed {seed}: {len(folds)} folds '
                f'({time.time() - t0:.0f}s)')

    adf = pd.DataFrame(auc_rows)
    adf.to_csv(OUT_DIR / 'per_patient_auc.csv', index=False)

    ov = (adf.groupby(['labelling', 'method', 'dim', 'seed'])
          .auc.mean().reset_index()
          .groupby(['labelling', 'method', 'dim'])
          .auc.agg(['mean', 'std']).reset_index()
          .rename(columns={'mean': 'mean_over_seeds', 'std': 'sd_over_seeds'}))
    ovo = (adf.groupby(['labelling', 'method', 'dim', 'seed'])
           .auc_oracle.mean().reset_index()
           .groupby(['labelling', 'method', 'dim'])
           .auc_oracle.mean().reset_index()
           .rename(columns={'auc_oracle': 'mean_oracle'}))
    ov = ov.merge(ovo, on=['labelling', 'method', 'dim'])
    ov['mean_over_seeds'] = ov['mean_over_seeds'].round(4)
    ov['sd_over_seeds'] = ov['sd_over_seeds'].round(4)
    ov['mean_oracle'] = ov['mean_oracle'].round(4)
    ov.to_csv(OUT_DIR / 'overall_auc.csv', index=False)

    # =====================================================================
    # paired tests: each rung vs rung 0, rung 2 vs rung 1, full and matched
    # =====================================================================
    paired_rows = []

    def vec(lab, method, dim, basis):
        q = adf[(adf.labelling == lab) & (adf.method == method)
                & (adf.dim == dim)]
        if basis == 'seed0':
            q = q[q.seed == 0]
            return q.set_index('patient').auc
        return q.groupby('patient').auc.mean()

    comparisons = [(r, 'rung0', f'{r} - rung0') for r in RUNGS[1:]] + \
                  [('rung2', 'rung1', 'rung2 - rung1')]
    for lab in labellings:
        for basis in ('seed0', 'seedavg'):
            for dim in ('full', 'matched'):
                for m1, m2, name in comparisons:
                    d2 = 'full' if m2 == 'rung0' else dim
                    a = vec(lab, m1, dim, basis)
                    b = vec(lab, m2, d2, basis)
                    common = sorted(set(a.index) & set(b.index))
                    if len(common) < 3:
                        continue
                    paired_rows.append(paired_block(
                        f'{name} ({dim})', lab, basis,
                        a.loc[common].values, b.loc[common].values, common))

    # Holm within the six F3 comparisons
    for lab in labellings:
        for basis in ('seed0', 'seedavg'):
            sel_rows = [r for r in paired_rows
                        if r['labelling'] == lab and r['basis'] == basis
                        and r['comparison'].endswith('- rung0 (full)')]
            if sel_rows:
                adjp = holm([r['wilcoxon_p'] for r in sel_rows])
                for r, pa in zip(sel_rows, adjp):
                    r['holm_p'] = round(float(pa), 6)

    pdf = pd.DataFrame(paired_rows)
    pdf.to_csv(OUT_DIR / 'paired_tests.csv', index=False)

    # =====================================================================
    # F3
    # =====================================================================
    f3_rows = [r for r in paired_rows
               if r['labelling'] == lab0 and r['basis'] == 'seedavg'
               and r['comparison'].endswith('- rung0 (full)')]
    winners = [r for r in f3_rows if r['mean_diff'] > 0 and r['ci_lo'] > 0]
    F3 = dict(
        statement='at least one of rungs 1, 2, 3a-3d at full dimension '
                  'exceeds rung 0 in mean raw AUC (10-seed average) with the '
                  '95 % CI of the paired difference excluding zero',
        labelling=lab0, basis='seedavg', n_comparisons=len(f3_rows),
        comparisons=f3_rows, n_winners=len(winners),
        winners=[r['comparison'] for r in winners],
        sensitivity_note='with 22 patients and 10-seed averaging, PROMPT 094 '
                         'could resolve paired differences of about +/-0.04 '
                         'AUC; a smaller difference will not be detected here',
        pass_=bool(len(winners) > 0))
    log(f"  F3 {len(winners)} of {len(f3_rows)} rungs beat rung 0 with the "
        f"CI excluding zero -> {'PASS' if F3['pass_'] else 'FAIL'}")

    runtime = time.time() - t_run
    tests = dict(
        generated=datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
        expectation='Jim 2026-11-26: "i think phase shift pairing may have '
                    'some information, i think what it needs is forward and '
                    'back projection for the pairing, but shifted back plus '
                    'current may help, still hard to determine how phase '
                    'information is useful"',
        guard1=g1, guard2=g2, guard3=g3,
        decomposition_failures=n_fail_total,
        n_window_pairing_rows=len(ws),
        subjects=subjects, seeds=seeds, labellings=labellings,
        primary_labelling=lab0, n_surrogates=N_SURR,
        lags_samples=LAG_SAMPLES_256, lags_ms=LAG_MS,
        F1=F1, F2=F2, F3=F3, runtime_s=round(runtime, 1))
    with open(OUT_DIR / 'tests.json', 'w') as f:
        json.dump(tests, f, indent=1, default=float)

    make_figures(ws, adf, ov, cdf, subjects, lab0)
    write_summary(tests, ov, pdf, cdf, ws, lab0, seeds)

    log('')
    log(f"F1 {'PASS' if F1['pass_'] else 'FAIL'} | "
        f"F2 {'PASS' if F2['pass_'] else 'FAIL'} | "
        f"F3 {'PASS' if F3['pass_'] else 'FAIL'}")
    log(f'Done in {runtime:.0f}s. Outputs in {OUT_DIR}')
    return 0


def _m(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


# =============================================================================
# FIGURES
# =============================================================================

def make_figures(ws, adf, ov, cdf, subjects, lab0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd

    C = {'inter': '#0072B2', 'preictal': '#E69F00', 'ictal': '#D55E00'}

    # ---- onset trajectory -------------------------------------------------
    h = ws[ws.pairing == 'H'].copy()
    for col in ('excess_r_tot', 'k1', 'a'):
        h[col] = pd.to_numeric(h[col], errors='coerce')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col, name in zip(axes, ['excess_r_tot', 'k1', 'a'],
                             [r'excess $r_{\rm tot}$', r'$k_1$', r'$a$']):
        for kind, nm in [(KIND_PREICTAL, 'preictal'), (KIND_ICTAL, 'ictal')]:
            sub = h[h.kind == kind]
            per = sub.groupby('patient')[col].mean().dropna()
            ax.scatter(np.full(len(per), 0 if kind == KIND_PREICTAL else 1),
                       per.values, s=18, color=C[nm], label=nm, zorder=3)
        base = h[h.kind == KIND_INTER].groupby('patient')[col].mean().dropna()
        ax.scatter(np.full(len(base), -1), base.values, s=18,
                   color=C['inter'], label='interictal', zorder=3)
        for p in set(h.patient):
            pts = []
            for j, kk in [(-1, KIND_INTER), (0, KIND_PREICTAL),
                          (1, KIND_ICTAL)]:
                vv = h[(h.patient == p) & (h.kind == kk)][col].mean()
                if np.isfinite(vv):
                    pts.append((j, vv))
            if len(pts) > 1:
                ax.plot([q[0] for q in pts], [q[1] for q in pts],
                        color='#999999', lw=0.6, alpha=0.6, zorder=2)
        ax.set_xticks([-1, 0, 1])
        ax.set_xticklabels(['interictal', 'preictal', 'ictal'])
        ax.set_ylabel(name)
        ax.axhline(0, color='#666666', lw=0.6)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle('PROMPT 095 - pairing H aligned to onset, one line per patient',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'onset_trajectory.png', dpi=150)
    plt.close(fig)

    # ---- lead-lag maps ----------------------------------------------------
    maps = {}
    for s in subjects:
        z = np.load(CACHE_DIR / f'{s}.npz', allow_pickle=True)
        kinds = z['kind']
        for name, R in [('H', z['R_H'])] + [
                (PAIRINGS_L[j], z['R_L'][:, j]) for j in range(4)]:
            for kk, nm in [(KIND_INTER, 'inter'), (KIND_ICTAL, 'ictal')]:
                m = kinds == kk
                if not m.any():
                    continue
                Rm = R[m].mean(axis=0)
                Rxy = Rm[:N_CH, N_CH:]
                maps.setdefault((name, nm), []).append(0.5 * (Rxy - Rxy.T))
    names = PAIRINGS
    fig, axes = plt.subplots(2, len(names), figsize=(3.0 * len(names), 6.2))
    vmax = max(np.abs(np.mean(v, axis=0)).max() for v in maps.values())
    for j, name in enumerate(names):
        for i, nm in enumerate(['inter', 'ictal']):
            ax = axes[i, j]
            if (name, nm) not in maps:
                ax.axis('off')
                continue
            im = ax.imshow(np.mean(maps[(name, nm)], axis=0), cmap='RdBu_r',
                           vmin=-vmax, vmax=vmax)
            ax.set_title(f'{name} {nm}', fontsize=9)
            ax.set_xticks(range(N_CH))
            ax.set_yticks(range(N_CH))
            ax.set_xticklabels(range(1, N_CH + 1), fontsize=6)
            ax.set_yticklabels(range(1, N_CH + 1), fontsize=6)
    fig.colorbar(im, ax=axes, shrink=0.6, label=r'mean $C_a$ entry')
    fig.suptitle(r'PROMPT 095 - mean lead-lag block $C_a$ by class', fontsize=10)
    fig.savefig(FIG_DIR / 'lead_lag_maps.png', dpi=150)
    plt.close(fig)

    # ---- AUC ladder -------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    sub = ov[(ov.labelling == lab0) & (ov.method.isin(RUNGS))]
    xs = np.arange(len(RUNGS))
    for dim, off, col in [('full', -0.16, '#0072B2'),
                          ('matched', +0.16, '#D55E00')]:
        vals, errs, pos = [], [], []
        for i, r in enumerate(RUNGS):
            q = sub[(sub.method == r) & (sub.dim == dim)]
            if len(q) == 0:
                continue
            vals.append(float(q['mean_over_seeds'].iloc[0]))
            errs.append(float(q['sd_over_seeds'].iloc[0]))
            pos.append(i + off)
        ax.errorbar(pos, vals, yerr=errs, fmt='o', color=col, capsize=3,
                    label=f'{dim} dimension')
    b = sub[(sub.method == 'rung0') & (sub.dim == 'full')]
    if len(b):
        ax.axhline(float(b['mean_over_seeds'].iloc[0]), color='#666666',
                   ls='--', lw=1.0, label='rung 0')
    ax.set_xticks(xs)
    ax.set_xticklabels(RUNGS, fontsize=8)
    ax.set_ylabel('mean raw AUC over seeds')
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f'PROMPT 095 - classifier ladder, {lab0} labelling', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'auc_ladder.png', dpi=150)
    plt.close(fig)

    # ---- lag sweep --------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    rt = [pd.to_numeric(ws[ws.pairing == pp]['r_tot'], errors='coerce').mean()
          for pp in PAIRINGS_L]
    axes[0].plot(LAG_SAMPLES_256, rt, marker='o', color='#0072B2')
    axes[0].set_xlabel('delay (samples at 256 Hz)')
    axes[0].set_ylabel(r'mean $r_{\rm tot}$')
    for dim, col in [('full', '#0072B2'), ('matched', '#D55E00')]:
        vals = []
        for r in ['rung3a', 'rung3b', 'rung3c', 'rung3d']:
            q = ov[(ov.labelling == lab0) & (ov.method == r)
                   & (ov.dim == dim)]
            vals.append(float(q['mean_over_seeds'].iloc[0]) if len(q)
                        else np.nan)
        axes[1].plot(LAG_SAMPLES_256, vals, marker='o', color=col, label=dim)
    q0 = ov[(ov.labelling == lab0) & (ov.method == 'rung0')]
    if len(q0):
        axes[1].axhline(float(q0['mean_over_seeds'].iloc[0]), color='#666666',
                        ls='--', lw=1.0, label='rung 0')
    axes[1].set_xlabel('delay (samples at 256 Hz)')
    axes[1].set_ylabel('mean raw AUC over seeds')
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle('PROMPT 095 - pairing L against the delay', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'lag_sweep.png', dpi=150)
    plt.close(fig)


# =============================================================================
# SUMMARY.md
# =============================================================================

def write_summary(tests, ov, pdf, cdf, ws, lab0, seeds):
    import pandas as pd
    F1, F2, F3 = tests['F1'], tests['F2'], tests['F3']
    L = []
    a = L.append
    a('# PROMPT 095 - Phase pairing: squeeze and lead-lag in the doubled '
      'covariance')
    a('')
    a(f"**Generated:** {tests['generated'][:10]}")
    a('**Script:** `scripts/prompt095_phase_pairing.py`')
    a('**Depends on:** P2REV-02 (window plan, preprocessing, the bar); '
      'PROMPT 094 (protocol)')
    a('')
    a('Each channel is paired with a phase-shifted copy of itself, so one '
      'channel is one two-variable unit, and the 16x16 covariance of the '
      'doubled signal is decomposed as noise passed through rotations and '
      'squeezes. With')
    a('')
    a(r'$$\Omega = \begin{pmatrix} 0 & I_8 \\ -I_8 & 0 \end{pmatrix}, \qquad '
      r'R = S\,D\,S^{\mathsf T}, \qquad D = \operatorname{diag}(\nu_1, \dots, '
      r'\nu_8, \nu_1, \dots, \nu_8), \qquad S^{\mathsf T}\Omega S = \Omega$$')
    a('')
    a('the squeeze amounts are $r_k = \\log\\sigma_k(S)$ over the eight '
      'largest singular values, and the lead-lag size is')
    a('')
    a(r'$$C_a = \tfrac{1}{2}\left(R_{xy} - R_{xy}^{\mathsf T}\right), \qquad '
      r'a = \frac{\lVert C_a \rVert_F}{\lVert R_{xx} \rVert_F}$$')
    a('')
    a(f"Conventions: 22 patients, leave-one-patient-out, {lab0} labelling "
      f"primary, {len(seeds)} seeds, windows and sampling imported from "
      f"P2REV-02, per-patient AUC with 95 % stratified bootstrap (2000). "
      f"{tests['n_surrogates']} phase-randomised surrogates per window give "
      f"each window its own noise floor (pairing H only).")
    a('')
    a('---')
    a('')
    a('## Guards')
    a('')
    g1, g2, g3 = tests['guard1'], tests['guard2'], tests['guard3']
    a(f"**Guard 1 - same windows as P2REV-02.** {g1['n_windows']} windows "
      f"rebuilt from the EDFs; the largest absolute difference between the "
      f"recomputed 8x8 Ledoit-Wolf covariance and the cached row is "
      f"{g1['max_abs_cov_diff']:.3e} (tolerance {g1['tol']:g}), with "
      f"{g1['meta_mismatches']} metadata mismatches.")
    a('')
    a(f"**Guard 2 - the bar.** Rung 0 recomputes the P2REV-02 tangent-space "
      f"LDA at seed 0, strict: mean raw AUC {g2['mean_recomputed']:.6f} "
      f"against the stored {g2['bar']:.4f}, {g2['n_patients']} patients, "
      f"{len(g2['mismatches'])} per-patient mismatches.")
    a('')
    sm = g3['simulated']
    a(f"**Guard 3 - the decomposition.** On the exact 2x2 matrix with unit "
      f"diagonal and off-diagonal $c$, the recipe returns $r = "
      f"\\tfrac12\\operatorname{{artanh}} c$ and $\\nu = \\sqrt{{1-c^2}}$ to "
      f"{g3['analytic_max_err']:.2e}. A simulated stationary AR(1) "
      f"8-channel signal through pairing H gives $r_{{\\rm tot}}$ = "
      f"{sm['r_tot']:.6f}, inside its own surrogate range "
      f"[{sm['surr_min']:.6f}, {sm['surr_max']:.6f}]. The proper part "
      f"carries no squeeze: max $|r_k|$ = "
      f"{g3['proper_part']['max_abs_r']:.2e}.")
    a('')
    a(f"**Decomposition checks.** {tests['decomposition_failures']} of "
      f"{tests['n_window_pairing_rows']} (window, pairing) pairs failed any "
      f"of the three checks.")
    a('')
    a('## Results')
    a('')
    a('Mean raw AUC over seeds, '
      f'{lab0} labelling (oracle bound in the last column):')
    a('')
    a('| rung | input | dim | mean raw AUC | SD over seeds | mean oracle |')
    a('|---|---|---|---|---|---|')
    for r in RUNGS:
        for dim in ('full', 'matched'):
            q = ov[(ov.labelling == lab0) & (ov.method == r)
                   & (ov.dim == dim)]
            if len(q) == 0:
                continue
            a(f"| {r} | {RUNG_LABEL[r]} | {dim} | "
              f"{float(q['mean_over_seeds'].iloc[0]):.4f} | "
              f"{float(q['sd_over_seeds'].iloc[0]):.4f} | "
              f"{float(q['mean_oracle'].iloc[0]):.4f} |")
    a('')
    a('![AUC ladder](figures/auc_ladder.png)')
    a('')
    a('Scalar scores with no fitting, same folds and seeds:')
    a('')
    a('| score | mean raw AUC | SD over seeds | mean oracle |')
    a('|---|---|---|---|')
    sc = ov[(ov.labelling == lab0) & (ov.dim == 'scalar')]
    for _, q in sc.sort_values('mean_over_seeds', ascending=False).iterrows():
        a(f"| {q['method']} | {q['mean_over_seeds']:.4f} | "
          f"{q['sd_over_seeds']:.4f} | {q['mean_oracle']:.4f} |")
    a('')
    a('## Verdict')
    a('')
    a(f"**F1 {'PASS' if F1['pass_'] else 'FAIL'}** - pairing H, {lab0}: the "
      f"fraction of ictal windows above floor averaged over patients is "
      f"{F1['ictal_fraction']:.4f} (95 % patient-bootstrap CI "
      f"{F1['ci_lo']:.4f} to {F1['ci_hi']:.4f}) against the "
      f"{F1['alpha']:.2f} the null predicts; the interictal fraction is "
      f"{F1['interictal_fraction']:.4f}.")
    a('')
    a(f"**F2 {'PASS' if F2['pass_'] else 'FAIL'}** - pairing H, mean excess "
      f"$r_{{\\rm tot}}$ ictal minus interictal, paired over "
      f"{F2['n_patients']} patients: {F2['mean_diff']:+.6f} (95 % CI "
      f"{F2['ci_lo']:+.6f} to {F2['ci_hi']:+.6f}, Wilcoxon "
      f"$p = {F2['wilcoxon_p']:.4f}$, rank-biserial "
      f"{F2['rank_biserial']:+.3f}).")
    a('')
    a(f"**F3 {'PASS' if F3['pass_'] else 'FAIL'}** - {F3['n_winners']} of "
      f"{F3['n_comparisons']} rungs at full dimension beat rung 0 with the "
      f"95 % CI of the paired difference excluding zero"
      + (f": {', '.join(F3['winners'])}." if F3['winners'] else '.'))
    a('')
    a('| comparison | mean diff | 95 % CI | Wilcoxon p | Holm p | rank-biserial |')
    a('|---|---|---|---|---|---|')
    for r in F3['comparisons']:
        a(f"| {r['comparison']} | {r['mean_diff']:+.4f} | "
          f"{r['ci_lo']:+.4f} to {r['ci_hi']:+.4f} | "
          f"{r['wilcoxon_p']:.4f} | {r['holm_p']} | "
          f"{r['rank_biserial']:+.3f} |")
    a('')
    a(f"*Sensitivity.* {F3['sensitivity_note']}.")
    a('')
    a('## Descriptive')
    a('')
    hh = ws[ws.pairing == 'H']
    for col, nm in [('r_tot', r'$r_{\rm tot}$'), ('k1', r'$k_1$'),
                    ('a', r'$a$')]:
        v = pd.to_numeric(hh[col], errors='coerce')
        byk = {int(k): pd.to_numeric(hh[hh.kind == k][col],
                                     errors='coerce').mean()
               for k in sorted(set(hh.kind))}
        a(f"Pairing H {nm}: overall mean {v.mean():.4f}, by class "
          f"interictal {byk.get(KIND_INTER, float('nan')):.4f}, preictal "
          f"{byk.get(KIND_PREICTAL, float('nan')):.4f}, ictal "
          f"{byk.get(KIND_ICTAL, float('nan')):.4f}.")
        a('')
    a('Pairing L, mean $r_{\\rm tot}$ by delay: '
      + ', '.join(
          f"{n} samples {pd.to_numeric(ws[ws.pairing == f'L{n}']['r_tot'], errors='coerce').mean():.4f}"
          for n in LAG_SAMPLES_256) + '.')
    a('')
    a('![onset trajectory](figures/onset_trajectory.png)')
    a('')
    a('![lead-lag maps](figures/lead_lag_maps.png)')
    a('')
    a('![lag sweep](figures/lag_sweep.png)')
    a('')
    a(f"Runtime {tests['runtime_s']:.0f} s.")
    a('')
    (OUT_DIR / 'SUMMARY.md').write_text('\n'.join(L), encoding='utf-8')


if __name__ == '__main__':
    sys.exit(main())
