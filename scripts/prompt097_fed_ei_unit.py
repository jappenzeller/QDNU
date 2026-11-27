#!/usr/bin/env python3
"""
================================================================================
PROMPT 097 - Fed E/I unit, stage 1: one channel, two qubits, two routings
================================================================================

One unit is one EEG channel with an excitatory qubit E and an inhibitory qubit
I. The signal is not summarised first: each sample of the preprocessed channel
gives the qubits a small push and the state builds over the window. The unit
resonates at a chosen frequency f0, E drives I, I pushes back on E, and both
leak. Two routings of the signal are compared with everything else identical:
Method A pumps both E and I, Method B pumps E only. There is no coupling
between channels in this stage.

--------------------------------------------------------------------------------
EXPECTATION BLOCK  (written into this script before it was run)
--------------------------------------------------------------------------------

    Jim's stated expectation (2026-11-27): "i think pumping the inhibitory
    will make it more unstable"

    As a prediction: Method A is less stable than Method B.

--------------------------------------------------------------------------------
PRE-DECLARED  (written into this script before it was run)
--------------------------------------------------------------------------------

    Derived from the expectation block. All are reported whatever they show.

    For each item: per patient, average the quantity over that patient's
    interictal windows and the 8 channels, for Method A and Method B at the
    primary cell. Take A minus B, paired over the 22 patients: mean
    difference, 95 % bootstrap CI (2000 resamples over patients, rng 42),
    Wilcoxon exact with Pratt, rank-biserial. Do this separately at each of
    the four frequencies.

    - U1 (primary) - swing. Relative swing of p_E.
    - U2 - limits. Fraction of time with p_E > 0.40 or p_E < 0.01.
    - U3 - sensitivity.

    Verdict for each item: at one frequency, "A less stable" if the CI is
    entirely above zero, "B less stable" if entirely below, otherwise "no
    difference". Overall PASS if A is less stable at three or four of the four
    frequencies, REVERSED if B is less stable at three or four, otherwise
    MIXED.

--------------------------------------------------------------------------------
THE UNIT
--------------------------------------------------------------------------------

Qubit order is E then I, so an operator on the pair is kron(op_E, op_I) and the
basis is |00>, |01>, |10>, |11> with |1> excited. Each window starts in
|00><00|. For sample n of one channel with value x_n (after preprocess_eeg, so
unit variance over the window) the four steps are applied in this order:

    1. Pump.  phi_n = 2 pi f0 n / fs and

           R_n = [[cos(eta x_n / 2),        -i e^{-i phi_n} sin(eta x_n / 2)],
                  [-i e^{i phi_n} sin(eta x_n / 2),   cos(eta x_n / 2)      ]]

       Method B applies R_n to E only, Method A applies the same R_n to E and
       to I.
    2. E drives I.  U_EI = |0><0|_E kron 1 + |1><1|_E kron Ry(theta).
    3. I pushes back on E.  K0 = 1 kron |0><0|_I + diag(1, sqrt(1-g)) kron
       |1><1|_I and K1 = [[0, sqrt(g)], [0, 0]] kron |1><1|_I.
    4. Leak.  Amplitude damping of strength gamma on E, then on I.

Steps 2 to 4 do not depend on the sample, so they are composed once per grid
cell into a single 16x16 superoperator acting on vec(rho) (row-major, so
K rho K^dagger becomes kron(K, conj(K))). Only the pump is data-dependent and
is applied as a batch of 4x4 unitaries, one per (window, channel). The
simulation is vectorised over windows and channels.

After each sample p_E and p_I are recorded; <Z_E Z_I> is recorded at the end of
the window. Statistics start after a 2 s burn-in.

--------------------------------------------------------------------------------
SETTINGS  (nothing is trained)
--------------------------------------------------------------------------------

gamma = 0.05 per sample; f0 = 3, 6, 10, 20 Hz; theta in {0.1, 0.2, 0.4} and
g in {0.1, 0.2, 0.4} with primary cell theta = g = 0.2; burn-in 2 s. One eta
per frequency, found by bisection so that with the couplings off (theta = 0,
g = 0) the mean p_E over all interictal windows and all 8 channels, after
burn-in, is 0.20 +/- 0.005. Because eta is set on interictal windows of all
patients, any class difference here is descriptive.

--------------------------------------------------------------------------------
GUARDS
--------------------------------------------------------------------------------

    1. Same windows as P2REV-02: PROMPT 095's rebuild and guard 1, by import.
    2. Valid operations: on 1000 random two-qubit density matrices each of the
       four steps preserves the trace to 1e-12 and keeps the smallest
       eigenvalue above -1e-12. The worst trace error and smallest eigenvalue
       are tracked during the full run as well.
    3. Resonance reference: couplings off, f0 = 10 Hz, eta = 0.02,
       gamma = 0.02, input sqrt(2) sin(2 pi f t) for 20 s at 256 Hz, mean p_E
       over the last 10 s is 0.245 +/- 0.005 at f = 10 Hz and below 0.002 at
       f = 20 Hz, with p_I exactly 0.
    4. Calibration reached: the four eta values and the mean uncoupled p_E.
    5. Methods differ only by the one wire: Method A's code path with the pump
       on I disabled equals Method B to 1e-12 on 50 windows.

Everything is seeded from zlib.crc32; hash() is never used. BLAS is pinned to
one thread per worker.

Usage:
    python scripts/prompt097_fed_ei_unit.py [--subjects chb01,...] [--dry-run]
        [--jobs N] [--skip-build] [--skip-calib] [--skip-run]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

import p2rev02_classical_rerun as p2            # noqa: E402
import prompt095_phase_pairing as p95           # noqa: E402
from sagemaker.train_full_cohort import QUANTUM_CHANNELS   # noqa: E402

OUT_DIR = PROJECT_ROOT / 'results' / 'prompt097'
CACHE_DIR = OUT_DIR / 'cache'
SHARD_DIR = CACHE_DIR / 'shards'
FIG_DIR = OUT_DIR / 'figures'

N_CH = 8
GAMMA = 0.05                      # leak per sample
F0_LIST = [3.0, 6.0, 10.0, 20.0]
THETAS = [0.1, 0.2, 0.4]
GS = [0.1, 0.2, 0.4]
CELLS = [(t, g) for t in THETAS for g in GS]
PRIMARY_CELL = (0.2, 0.2)
BURN_IN_SEC = 2.0
CAL_TARGET = 0.20
CAL_TOL = 0.005
CAL_LADDER = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
CAL_MAX_ROUNDS = 40
CEILING = 0.40
FLOOR = 0.01
LAG_MAX_SEC = 0.5
SENS_EPS = 0.01
WIN_CHUNK = 200                   # windows per batch -> 1600 series per step
EIG_EVERY = 256                   # samples between eigenvalue checks
G2_N_DM = 1000
G2_TRACE_TOL = 1e-12
G2_EIG_TOL = -1e-12
G3_REF = dict(f0=10.0, eta=0.02, gamma=0.02, fs=256, dur=20.0,
              tail=10.0, f_on=10.0, f_off=20.0,
              target=0.245, tol=0.005, off_bar=0.002)
G5_N_WINDOWS = 50
G5_TOL = 1e-12
KIND_NAME = {p2.KIND_INTER: 'interictal', p2.KIND_ICTAL: 'ictal',
             p2.KIND_PREICTAL: 'preictal'}

STAT_NAMES = ['mean_pE', 'mean_pI', 'swing', 'rel_swing', 'frac_ceiling',
              'frac_floor', 'corr_EI', 'lag_ms', 'final_pE', 'final_pI',
              'final_ZZ', 'sensitivity']
AGG_NAMES = STAT_NAMES + ['frac_limits']
ITEM_QUANTITY = {'U1': 'rel_swing', 'U2': 'frac_limits', 'U3': 'sensitivity'}
ITEM_LABEL = {'U1': 'U1 (primary) - swing: relative swing of p_E',
              'U2': 'U2 - limits: fraction of time p_E > 0.40 or p_E < 0.01',
              'U3': 'U3 - sensitivity'}
SCALARS = ['mean_pE', 'mean_pI', 'final_ZZ']

I2 = np.eye(2)


def log(msg=''):
    print(f'{datetime.now():%H:%M:%S} | {msg}', flush=True)


def crc_seed(*parts) -> int:
    """PROMPT 095's seeding: stable across processes, unlike hash()."""
    return p95.crc_seed(*parts)


# =============================================================================
# THE UNIT
# =============================================================================

def ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array([[c, -s], [s, c]], float)


def kraus_drive(theta: float):
    """Step 2: |0><0|_E kron 1 + |1><1|_E kron Ry(theta)."""
    P0 = np.array([[1.0, 0.0], [0.0, 0.0]])
    P1 = np.array([[0.0, 0.0], [0.0, 1.0]])
    return [np.kron(P0, I2) + np.kron(P1, ry(theta))]


def kraus_pushback(g: float):
    """Step 3: a leak on E that acts only when I is excited."""
    P0 = np.array([[1.0, 0.0], [0.0, 0.0]])
    P1 = np.array([[0.0, 0.0], [0.0, 1.0]])
    K0 = np.kron(I2, P0) + np.kron(np.diag([1.0, np.sqrt(1.0 - g)]), P1)
    K1 = np.kron(np.array([[0.0, np.sqrt(g)], [0.0, 0.0]]), P1)
    return [K0, K1]


def kraus_damping(gamma: float, qubit: int):
    """Step 4: amplitude damping on E (qubit 0) or I (qubit 1)."""
    A0 = np.diag([1.0, np.sqrt(1.0 - gamma)])
    A1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]])
    if qubit == 0:
        return [np.kron(A0, I2), np.kron(A1, I2)]
    return [np.kron(I2, A0), np.kron(I2, A1)]


def superop(kraus) -> np.ndarray:
    """Row-major vec: vec(K rho K^dagger) = kron(K, conj(K)) vec(rho)."""
    return sum(np.kron(K, np.conj(K)) for K in kraus)


def fixed_superop(theta: float, g: float, gamma: float) -> np.ndarray:
    """Steps 2, 3 and 4 composed, in that order."""
    M = superop(kraus_drive(theta))
    M = superop(kraus_pushback(g)) @ M
    M = superop(kraus_damping(gamma, 0)) @ M
    M = superop(kraus_damping(gamma, 1)) @ M
    return M


def pump_rotation(angle_half: np.ndarray, e_minus: complex, e_plus: complex,
                  out: np.ndarray) -> np.ndarray:
    """R_n for a batch of samples; angle_half = eta x_n / 2."""
    c = np.cos(angle_half)
    s = np.sin(angle_half)
    out[:, 0, 0] = c
    out[:, 1, 1] = c
    out[:, 0, 1] = (-1j * e_minus) * s
    out[:, 1, 0] = (-1j * e_plus) * s
    return out


def kron_batch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Batched kron of 2x2 blocks: out[2i+k, 2j+l] = A[i,j] B[k,l]."""
    n = A.shape[0]
    return (A[:, :, None, :, None] * B[:, None, :, None, :]).reshape(n, 4, 4)


def simulate(x: np.ndarray, lengths: np.ndarray, fs: int, eta: float,
             f0: float, theta: float, g: float, gamma: float,
             method: str, pump_i_scale: float = 1.0,
             pE: np.ndarray | None = None, pI: np.ndarray | None = None,
             eig_every: int = EIG_EVERY):
    """One pass of the unit over a batch of (window, channel) series.

    x        (B, T) input samples, zero padded past each row's length
    lengths  (B,) number of real samples in each row
    method   'A' pumps E and I through the general kron(R, R_I) path, 'B'
             pumps E only through the kron(R, 1) path. pump_i_scale scales the
             angle of the pump on I inside Method A's path and is only used by
             guard 5.

    Fills pE and pI (B, T) and returns the end-of-window quantities plus the
    worst trace error and the smallest eigenvalue seen.
    """
    B, T = x.shape
    if pE is None:
        pE = np.empty((B, T), np.float32)
    if pI is None:
        pI = np.empty((B, T), np.float32)
    Mt = np.ascontiguousarray(
        fixed_superop(theta, g, gamma).T).astype(np.complex128)
    rho = np.zeros((B, 4, 4), np.complex128)
    rho[:, 0, 0] = 1.0
    phi = 2.0 * np.pi * f0 * np.arange(T) / float(fs)
    e_minus = np.exp(-1j * phi)
    e_plus = np.exp(1j * phi)
    R = np.empty((B, 2, 2), np.complex128)
    RI = np.empty((B, 2, 2), np.complex128)
    U_B = np.zeros((B, 4, 4), np.complex128)

    ends = {}
    for i, L in enumerate(lengths):
        ends.setdefault(int(L) - 1, []).append(i)
    ends = {t: np.array(v, int) for t, v in ends.items()}
    fin = {k: np.full(B, np.nan) for k in ('pE', 'pI', 'ZZ')}

    max_trace_err = 0.0
    min_eig = 1.0
    half_eta = 0.5 * float(eta)

    for t in range(T):
        ang = half_eta * x[:, t].astype(np.float64)
        pump_rotation(ang, e_minus[t], e_plus[t], R)
        if method == 'A':
            if pump_i_scale == 1.0:
                U = kron_batch(R, R)
            else:
                pump_rotation(pump_i_scale * ang, e_minus[t], e_plus[t], RI)
                U = kron_batch(R, RI)
        else:
            U_B[:, 0, 0] = R[:, 0, 0]
            U_B[:, 1, 1] = R[:, 0, 0]
            U_B[:, 0, 2] = R[:, 0, 1]
            U_B[:, 1, 3] = R[:, 0, 1]
            U_B[:, 2, 0] = R[:, 1, 0]
            U_B[:, 3, 1] = R[:, 1, 0]
            U_B[:, 2, 2] = R[:, 1, 1]
            U_B[:, 3, 3] = R[:, 1, 1]
            U = U_B
        rho = U @ rho @ np.conj(np.swapaxes(U, 1, 2))
        rho = (rho.reshape(B, 16) @ Mt).reshape(B, 4, 4)

        d = rho.reshape(B, 16)[:, ::5].real
        pE[:, t] = d[:, 2] + d[:, 3]
        pI[:, t] = d[:, 1] + d[:, 3]
        err = float(np.max(np.abs(d.sum(1) - 1.0)))
        if err > max_trace_err:
            max_trace_err = err
        if t % eig_every == 0 or t == T - 1:
            ev = float(np.linalg.eigvalsh(rho).min())
            if ev < min_eig:
                min_eig = ev
        if t in ends:
            rows = ends[t]
            dd = d[rows]
            fin['pE'][rows] = dd[:, 2] + dd[:, 3]
            fin['pI'][rows] = dd[:, 1] + dd[:, 3]
            fin['ZZ'][rows] = dd[:, 0] - dd[:, 1] - dd[:, 2] + dd[:, 3]

    return dict(pE=pE, pI=pI, final_pE=fin['pE'], final_pI=fin['pI'],
                final_ZZ=fin['ZZ'], max_trace_err=max_trace_err,
                min_eig=min_eig)


def series_stats(pE, pI, lengths, fs, burn, pE_pert=None):
    """Per-row statistics after burn-in. Returns {name: (B,) array}.

    The lag is the shift within +/- LAG_MAX_SEC that maximises the raw
    cross-covariance of p_E and p_I; a positive lag means p_I runs behind
    p_E.
    """
    from scipy.fft import irfft, next_fast_len, rfft
    B = pE.shape[0]
    out = {k: np.full(B, np.nan) for k in STAT_NAMES}
    maxlag = int(round(LAG_MAX_SEC * fs))
    for L in np.unique(lengths):
        L = int(L)
        rows = np.where(lengths == L)[0]
        n = L - burn
        if n < 4:
            continue
        a = pE[rows, burn:L].astype(np.float64)
        b = pI[rows, burn:L].astype(np.float64)
        ma, mb = a.mean(1), b.mean(1)
        sd = a.std(1)
        out['mean_pE'][rows] = ma
        out['mean_pI'][rows] = mb
        out['swing'][rows] = sd
        with np.errstate(divide='ignore', invalid='ignore'):
            out['rel_swing'][rows] = np.where(ma > 0, sd / ma, np.nan)
        out['frac_ceiling'][rows] = (a > CEILING).mean(1)
        out['frac_floor'][rows] = (a < FLOOR).mean(1)
        ca = a - ma[:, None]
        cb = b - mb[:, None]
        den = np.sqrt((ca ** 2).sum(1) * (cb ** 2).sum(1))
        with np.errstate(divide='ignore', invalid='ignore'):
            out['corr_EI'][rows] = np.where(den > 0,
                                            (ca * cb).sum(1) / den, np.nan)
        ml = int(min(maxlag, n - 1))
        nfft = next_fast_len(n + ml + 1)
        FA = rfft(ca, nfft, axis=1)
        FB = rfft(cb, nfft, axis=1)
        cc = irfft(np.conj(FA) * FB, nfft, axis=1)
        full = np.concatenate([cc[:, nfft - ml:], cc[:, :ml + 1]], axis=1)
        out['lag_ms'][rows] = (np.argmax(full, axis=1) - ml) / float(fs) * 1e3
        if pE_pert is not None:
            ap = pE_pert[rows, burn:L].astype(np.float64)
            out['sensitivity'][rows] = np.abs(a - ap).mean(1) / SENS_EPS
    return out


# =============================================================================
# GUARD 2 - valid operations
# =============================================================================

def guard_operations(n_dm: int = G2_N_DM) -> dict:
    """Each of the four steps on random two-qubit density matrices."""
    rng = np.random.default_rng(crc_seed('prompt097', 'guard2'))
    steps = ['pump', 'drive', 'pushback', 'leak']
    worst = {s: dict(trace_err=0.0, min_eig=1.0) for s in steps}
    for _ in range(n_dm):
        G = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        rho = G @ G.conj().T
        rho = rho / np.trace(rho).real
        ang = rng.uniform(-np.pi, np.pi)
        phi = rng.uniform(0.0, 2.0 * np.pi)
        th = rng.uniform(0.0, 1.0)
        gg = rng.uniform(0.0, 1.0)
        c, s = np.cos(ang / 2.0), np.sin(ang / 2.0)
        R = np.array([[c, -1j * np.exp(-1j * phi) * s],
                      [-1j * np.exp(1j * phi) * s, c]])
        kr = dict(pump=[np.kron(R, R)], drive=kraus_drive(th),
                  pushback=kraus_pushback(gg), leak=None)
        for name in steps:
            if name == 'leak':
                out = rho
                for q in (0, 1):
                    out = sum(K @ out @ K.conj().T
                              for K in kraus_damping(GAMMA, q))
            else:
                out = sum(K @ rho @ K.conj().T for K in kr[name])
            te = abs(float(np.trace(out).real) - 1.0)
            ev = float(np.linalg.eigvalsh(out).min())
            worst[name]['trace_err'] = max(worst[name]['trace_err'], te)
            worst[name]['min_eig'] = min(worst[name]['min_eig'], ev)
    ok = all(worst[s]['trace_err'] < G2_TRACE_TOL
             and worst[s]['min_eig'] > G2_EIG_TOL for s in steps)
    return dict(n_density_matrices=n_dm, trace_tol=G2_TRACE_TOL,
                eig_tol=G2_EIG_TOL, per_step=worst, ok=bool(ok))


# =============================================================================
# GUARD 3 - resonance reference
# =============================================================================

def guard_resonance() -> dict:
    """The architect's reference numbers on an artificial sine input."""
    ref = G3_REF
    fs = int(ref['fs'])
    T = int(ref['dur'] * fs)
    tail = int(ref['tail'] * fs)
    out = {}
    for tag, f in (('on', ref['f_on']), ('off', ref['f_off'])):
        t = np.arange(T) / float(fs)
        x = (np.sqrt(2.0) * np.sin(2.0 * np.pi * f * t))[None, :]
        r = simulate(x, np.array([T]), fs, ref['eta'], ref['f0'],
                     0.0, 0.0, ref['gamma'], 'B', eig_every=T)
        out[tag] = dict(f=float(f),
                        mean_pE_tail=float(r['pE'][0, T - tail:].mean()),
                        max_pI=float(np.max(np.abs(r['pI'][0]))))
    out.update(target=ref['target'], tol=ref['tol'], off_bar=ref['off_bar'])
    out['pI_zero'] = bool(out['on']['max_pI'] == 0.0
                          and out['off']['max_pI'] == 0.0)
    out['ok'] = bool(abs(out['on']['mean_pE_tail'] - ref['target'])
                     <= ref['tol']
                     and out['off']['mean_pE_tail'] < ref['off_bar']
                     and out['pI_zero'])
    return out


# =============================================================================
# WINDOW CACHE  (PROMPT 095's rebuild and guard 1, by import)
# =============================================================================

def build_subject(subject: str):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _build_subject(subject)


def _build_subject(subject: str):
    """Rebuild P2REV-02's windows for one patient and store the preprocessed
    samples. Guard 1 is PROMPT 095's, accumulated by its own tally."""
    tally = p95.new_guard1_tally()
    xs, lengths, kinds, sids, files, starts, rates = [], [], [], [], [], [], []
    for w in p95.iter_windows(subject, tally):
        xs.append(w['x'].astype(np.float32))
        lengths.append(w['x'].shape[1])
        kinds.append(w['kind'])
        sids.append(w['seizure_id'])
        files.append(w['fname'])
        starts.append(w['start'])
        rates.append(w['fs'])
    if not xs:
        return None
    T = int(max(lengths))
    X = np.zeros((len(xs), N_CH, T), np.float32)
    for i, x in enumerate(xs):
        X[i, :, :x.shape[1]] = x
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(CACHE_DIR / f'{subject}_x.npy', X)
    np.savez(CACHE_DIR / f'{subject}_meta.npz',
             length=np.array(lengths, int), kind=np.array(kinds, int),
             seizure_id=np.array(sids, int), src_file=np.array(files),
             start=np.array(starts, float), fs=np.array(rates, int))
    return dict(subject=subject, guard1=p95.guard1_summary(tally),
                n_windows=len(xs), fs=sorted(set(int(r) for r in rates)),
                n_samples=sorted(set(int(v) for v in lengths)))


def load_meta(subject: str) -> dict:
    z = np.load(CACHE_DIR / f'{subject}_meta.npz', allow_pickle=True)
    return {k: z[k] for k in z.files}


def load_x(subject: str, mmap: bool = True):
    return np.load(CACHE_DIR / f'{subject}_x.npy',
                   mmap_mode='r' if mmap else None)


def flatten_rows(X: np.ndarray, lengths: np.ndarray):
    """(n_win, 8, T) -> (n_win * 8, T) with channel fastest."""
    n, c, T = X.shape
    return (np.ascontiguousarray(X.reshape(n * c, T), dtype=np.float32),
            np.repeat(np.asarray(lengths, int), c))


# =============================================================================
# GUARD 4 - calibration of eta  (one worker call = one patient, many etas)
# =============================================================================

def calib_subject(args):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _calib_subject(args)


def _calib_subject(args):
    """Sum of mean p_E over this patient's interictal windows and 8 channels,
    with the couplings off, for each (f0, eta) asked for."""
    subject, jobs = args
    meta = load_meta(subject)
    sel = np.where(meta['kind'] == p2.KIND_INTER)[0]
    X = np.asarray(load_x(subject, mmap=True)[sel])
    fs = int(meta['fs'][0])
    burn = int(round(BURN_IN_SEC * fs))
    x, lengths = flatten_rows(X, meta['length'][sel])
    out = {}
    for f0, eta in jobs:
        tot, cnt = 0.0, 0
        for s in range(0, x.shape[0], WIN_CHUNK * N_CH):
            xb = x[s:s + WIN_CHUNK * N_CH]
            lb = lengths[s:s + WIN_CHUNK * N_CH]
            r = simulate(xb, lb, fs, eta, f0, 0.0, 0.0, GAMMA, 'B',
                         eig_every=10 ** 9)
            st = series_stats(r['pE'], r['pI'], lb, fs, burn)
            v = st['mean_pE']
            tot += float(np.nansum(v))
            cnt += int(np.sum(np.isfinite(v)))
        out[(f0, eta)] = (tot, cnt)
    return subject, out


def calibrate(subjects, parallel, verbose=True) -> dict:
    """One eta per frequency by bisection on the mean uncoupled p_E.

    All four frequencies advance in lockstep so that one round of parallel
    work covers all of them. The bracket is found first on a fixed geometric
    ladder, then the interval is halved until the mean is inside
    CAL_TARGET +/- CAL_TOL.
    """
    def evaluate(jobs):
        res = parallel(calib_subject, [(s, jobs) for s in subjects])
        acc = {j: [0.0, 0] for j in jobs}
        for _, out in res:
            for j, (tot, cnt) in out.items():
                acc[j][0] += tot
                acc[j][1] += cnt
        return {j: (acc[j][0] / acc[j][1] if acc[j][1] else np.nan)
                for j in jobs}

    ladder = evaluate([(f0, e) for f0 in F0_LIST for e in CAL_LADDER])
    if verbose:
        for f0 in F0_LIST:
            vals = ' '.join(f'{e:g}:{ladder[(f0, e)]:.4f}' for e in CAL_LADDER)
            log(f'  f0={f0:g} Hz ladder  {vals}')
    state, trace = {}, {}
    for f0 in F0_LIST:
        trace[f0] = [dict(eta=e, mean=float(ladder[(f0, e)]), stage='ladder')
                     for e in CAL_LADDER]
        state[f0] = dict(lo=None, hi=None, eta=None, mean=None, rounds=0,
                         bracketed=False)

    def absorb(f0, eta, mean, stage):
        st = state[f0]
        trace[f0].append(dict(eta=eta, mean=mean, stage=stage))
        if st['eta'] is None and abs(mean - CAL_TARGET) <= CAL_TOL:
            st.update(eta=eta, mean=mean)
        if mean < CAL_TARGET:
            if st['lo'] is None or eta > st['lo']:
                st['lo'] = eta
        else:
            if st['hi'] is None or eta < st['hi']:
                st['hi'] = eta
        st['bracketed'] = st['lo'] is not None and st['hi'] is not None

    for f0 in F0_LIST:
        for e in CAL_LADDER:
            absorb(f0, e, float(ladder[(f0, e)]), 'ladder')

    # extend the ladder if a frequency is not bracketed yet
    for _ in range(5):
        jobs = []
        for f0 in F0_LIST:
            st = state[f0]
            if st['eta'] is not None or st['bracketed']:
                continue
            jobs.append((f0, 2.0 * max(CAL_LADDER) if st['hi'] is None
                         else 0.5 * min(CAL_LADDER)))
        if not jobs:
            break
        means = evaluate(jobs)
        for (f0, eta) in jobs:
            absorb(f0, eta, float(means[(f0, eta)]), 'extend')
            if state[f0]['hi'] is None:
                CAL_LADDER.append(eta)
            else:
                CAL_LADDER.insert(0, eta)
        if verbose:
            log('  ladder extended: '
                + ' '.join(f'{f0:g}Hz eta={eta:g} -> '
                           f'{means[(f0, eta)]:.4f}' for f0, eta in jobs))
    rounds = 0
    while rounds < CAL_MAX_ROUNDS:
        jobs = []
        for f0 in F0_LIST:
            st = state[f0]
            if st['eta'] is None and st['bracketed']:
                jobs.append((f0, 0.5 * (st['lo'] + st['hi'])))
        if not jobs:
            break
        rounds += 1
        means = evaluate(jobs)
        for (f0, eta) in jobs:
            m = float(means[(f0, eta)])
            st = state[f0]
            st['rounds'] += 1
            trace[f0].append(dict(eta=eta, mean=m, stage='bisection'))
            if abs(m - CAL_TARGET) <= CAL_TOL:
                st.update(eta=eta, mean=m)
            elif m < CAL_TARGET:
                st['lo'] = eta
            else:
                st['hi'] = eta
            st['bracketed'] = st['lo'] is not None and st['hi'] is not None
        if verbose:
            got = ' '.join(f'{f0:g}Hz eta={means_eta(state, f0)}'
                           for f0 in F0_LIST)
            log(f'  bisection round {rounds}: {got}')
    etas = {f0: state[f0]['eta'] for f0 in F0_LIST}
    return dict(eta=etas,
                mean_pE={f0: state[f0]['mean'] for f0 in F0_LIST},
                rounds={f0: state[f0]['rounds'] for f0 in F0_LIST},
                bracketed={f0: state[f0]['bracketed'] for f0 in F0_LIST},
                trace=trace, target=CAL_TARGET, tol=CAL_TOL,
                n_subjects=len(subjects),
                ok=bool(all(etas[f0] is not None for f0 in F0_LIST)))


def means_eta(state, f0):
    st = state[f0]
    if st['eta'] is not None:
        return 'done'
    lo = 'none' if st['lo'] is None else f"{st['lo']:g}"
    hi = 'none' if st['hi'] is None else f"{st['hi']:g}"
    return f'[{lo},{hi}]'


# =============================================================================
# GUARD 5 - methods differ only by the one wire
# =============================================================================

def guard_one_wire(subject: str, eta: float, f0: float = 10.0) -> dict:
    """Method A's code path with the pump on I disabled must equal Method B."""
    meta = load_meta(subject)
    n = min(G5_N_WINDOWS, len(meta['length']))
    X = np.asarray(load_x(subject, mmap=True)[:n])
    fs = int(meta['fs'][0])
    x, lengths = flatten_rows(X, meta['length'][:n])
    th, g = PRIMARY_CELL
    a = simulate(x, lengths, fs, eta, f0, th, g, GAMMA, 'A',
                 pump_i_scale=0.0, eig_every=10 ** 9)
    b = simulate(x, lengths, fs, eta, f0, th, g, GAMMA, 'B',
                 eig_every=10 ** 9)
    d = {'pE': float(np.max(np.abs(a['pE'].astype(np.float64)
                                   - b['pE'].astype(np.float64)))),
         'pI': float(np.max(np.abs(a['pI'].astype(np.float64)
                                   - b['pI'].astype(np.float64)))),
         'final_ZZ': float(np.max(np.abs(a['final_ZZ'] - b['final_ZZ'])))}
    worst = max(d.values())
    return dict(subject=subject, n_windows=int(n), n_series=int(x.shape[0]),
                f0=float(f0), eta=float(eta), max_abs_diff=d,
                worst=worst, tol=G5_TOL, ok=bool(worst < G5_TOL))


# =============================================================================
# THE RUN  (one worker call = one patient, all cells)
# =============================================================================

def make_eps(files, starts, n_block, lengths, T):
    """Standard normal noise for the sensitivity run, one series per
    (window, channel), seeded from crc32("{file}|{start}|{channel}")."""
    eps = np.zeros((n_block * N_CH, T), np.float32)
    row = 0
    for i in range(n_block):
        for c in range(N_CH):
            L = int(lengths[row])
            rng = np.random.default_rng(
                crc_seed(str(files[i]), starts[i], c + 1))
            eps[row, :L] = rng.standard_normal(L)
            row += 1
    return eps


def run_subject(args):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _run_subject(args)


def _run_subject(args):
    """Every (window, channel, f0, method, cell) of one patient.

    Writes the patient's rows of unit_stats as a headerless .csv.gz shard and
    returns only what the analysis needs: per (f0, method, cell, kind) sums
    over the patient's windows and channels, the per-window channel-averaged
    scalars at the primary cell, the detail rows and series asked for, and the
    worst trace error and smallest eigenvalue seen.
    """
    subject, etas, cells, f0_list, want_detail = args
    t0 = time.time()
    meta = load_meta(subject)
    X = np.asarray(load_x(subject, mmap=False))
    n_win = X.shape[0]
    fs = int(meta['fs'][0])
    burn = int(round(BURN_IN_SEC * fs))
    kinds = meta['kind'].astype(int)
    files = meta['src_file']
    starts = meta['start'].astype(float)
    want_detail = [int(i) for i in want_detail]

    agg = {}
    scal = {(f0, m, s): np.full(n_win, np.nan)
            for f0 in f0_list for m in ('A', 'B') for s in SCALARS}
    detail, series = [], {}
    worst_trace, min_eig = 0.0, 1.0
    n_rows = 0

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(SHARD_DIR / f'{subject}.csv.gz', 'wt', newline='') as fh:
        for s0 in range(0, n_win, WIN_CHUNK):
            s1 = min(n_win, s0 + WIN_CHUNK)
            nb = s1 - s0
            x, lengths = flatten_rows(X[s0:s1], meta['length'][s0:s1])
            T = x.shape[1]
            row_kind = np.repeat(kinds[s0:s1], N_CH)
            prefix = [f'{subject},{files[i]},{starts[i]:g},'
                      f'{KIND_NAME[kinds[i]]},{c + 1},'
                      for i in range(s0, s1) for c in range(N_CH)]
            eps = None
            pE = np.empty((nb * N_CH, T), np.float32)
            pI = np.empty_like(pE)
            pEp = np.empty_like(pE)
            pIp = np.empty_like(pE)
            local_detail = [i for i in want_detail if s0 <= i < s1]

            for f0 in f0_list:
                eta = etas[f0]
                for method in ('A', 'B'):
                    for (th, gg) in cells:
                        primary = (th, gg) == PRIMARY_CELL
                        r = simulate(x, lengths, fs, eta, f0, th, gg, GAMMA,
                                     method, pE=pE, pI=pI)
                        worst_trace = max(worst_trace, r['max_trace_err'])
                        min_eig = min(min_eig, r['min_eig'])
                        pert = None
                        if primary:
                            if eps is None:
                                eps = make_eps(files[s0:s1], starts[s0:s1],
                                               nb, lengths, T)
                            r2 = simulate(x + SENS_EPS * eps, lengths, fs,
                                          eta, f0, th, gg, GAMMA, method,
                                          pE=pEp, pI=pIp)
                            worst_trace = max(worst_trace, r2['max_trace_err'])
                            min_eig = min(min_eig, r2['min_eig'])
                            pert = pEp
                        st = series_stats(pE, pI, lengths, fs, burn,
                                          pE_pert=pert)
                        st['final_pE'] = r['final_pE']
                        st['final_pI'] = r['final_pI']
                        st['final_ZZ'] = r['final_ZZ']

                        tail = f'{f0:g},{method},{th:g},{gg:g},'
                        cols = [st[k] for k in STAT_NAMES]
                        for p, vals in zip(prefix, zip(*cols)):
                            fh.write(p + tail + ','.join(
                                '' if not np.isfinite(v) else f'{v:.6g}'
                                for v in vals) + '\n')
                        n_rows += len(prefix)

                        vals = np.column_stack(
                            cols + [st['frac_ceiling'] + st['frac_floor']])
                        key0 = (f0, method, th, gg)
                        for kd in np.unique(row_kind):
                            m = row_kind == kd
                            key = key0 + (int(kd),)
                            if key not in agg:
                                agg[key] = [np.zeros(len(AGG_NAMES)),
                                            np.zeros(len(AGG_NAMES))]
                            v = vals[m]
                            good = np.isfinite(v)
                            agg[key][0] += np.where(good, v, 0.0).sum(0)
                            agg[key][1] += good.sum(0)

                        if primary:
                            for j, s in enumerate(SCALARS):
                                scal[(f0, method, s)][s0:s1] = np.nanmean(
                                    st[s].reshape(nb, N_CH), axis=1)
                        if primary and local_detail:
                            for i in local_detail:
                                rw = (i - s0) * N_CH
                                detail.append(dict(
                                    window=i, kind=KIND_NAME[kinds[i]],
                                    file=str(files[i]), start=float(starts[i]),
                                    f0=f0, method=method, channel=1,
                                    **{k: float(st[k][rw])
                                       for k in STAT_NAMES}))
                                if f0 == 10.0:
                                    L = int(lengths[rw])
                                    series[(i, method)] = dict(
                                        pE=pE[rw, :L].copy(),
                                        pI=pI[rw, :L].copy(),
                                        kind=KIND_NAME[kinds[i]], fs=fs)
    return dict(subject=subject, agg=agg, scal=scal, detail=detail,
                series=series, kind=kinds, n_rows=n_rows,
                worst_trace_err=worst_trace, min_eig=min_eig,
                seconds=time.time() - t0)


# =============================================================================
# ANALYSIS
# =============================================================================

def agg_frame(results):
    import pandas as pd
    rows = []
    for res in results:
        for (f0, method, th, gg, kd), (tot, cnt) in res['agg'].items():
            for j, name in enumerate(AGG_NAMES):
                if cnt[j] > 0:
                    rows.append(dict(patient=res['subject'], f0=f0,
                                     method=method, theta=th, g=gg,
                                     kind=KIND_NAME[kd], quantity=name,
                                     mean=tot[j] / cnt[j], n=int(cnt[j])))
    return pd.DataFrame(rows)


def verdict_from_ci(lo, hi):
    if lo > 0:
        return 'A less stable'
    if hi < 0:
        return 'B less stable'
    return 'no difference'


def paired_rows(adf, item, kind, cells, f0_list):
    """One paired A-minus-B block per (cell, frequency)."""
    import pandas as pd
    q = ITEM_QUANTITY[item]
    sub = adf[(adf['quantity'] == q) & (adf['kind'] == kind)]
    out = []
    for (th, gg) in cells:
        for f0 in f0_list:
            s = sub[(sub['theta'] == th) & (sub['g'] == gg)
                    & (sub['f0'] == f0)]
            piv = s.pivot_table(index='patient', columns='method',
                                values='mean')
            if 'A' not in piv or 'B' not in piv:
                continue
            piv = piv.dropna()
            a = piv['A'].to_numpy(float)
            b = piv['B'].to_numpy(float)
            if len(a) < 3:
                continue
            lo, hi = p2.boot_mean_ci(a - b)
            pw, _ = p2.wilcoxon_pratt(a, b)
            out.append(dict(
                item=item, kind=kind, f0=f0, theta=th, g=gg,
                mean_A=float(a.mean()), mean_B=float(b.mean()),
                mean_diff=float((a - b).mean()), ci_lo=lo, ci_hi=hi,
                wilcoxon_p=pw,
                rank_biserial=float(p2.pratt_rank_biserial(a, b)),
                verdict=verdict_from_ci(lo, hi),
                prespecified=int(kind == 'interictal'
                                 and (th, gg) == PRIMARY_CELL),
                n_patients=len(a)))
    return pd.DataFrame(out)


def overall_verdict(rows):
    n_a = int((rows['verdict'] == 'A less stable').sum())
    n_b = int((rows['verdict'] == 'B less stable').sum())
    if n_a >= 3:
        return 'PASS', n_a, n_b
    if n_b >= 3:
        return 'REVERSED', n_a, n_b
    return 'MIXED', n_a, n_b


def grid_agreement(pdf, item, f0_list):
    """How many of the 36 (cell, frequency) combinations agree in sign with
    the primary cell at the same frequency."""
    sub = pdf[(pdf['item'] == item) & (pdf['kind'] == 'interictal')]
    prim = {f0: np.sign(sub[(sub['f0'] == f0)
                            & (sub['theta'] == PRIMARY_CELL[0])
                            & (sub['g'] == PRIMARY_CELL[1])]
                        ['mean_diff'].iloc[0]) for f0 in f0_list}
    per_f0, n_same, n_tot = {}, 0, 0
    for f0 in f0_list:
        s = sub[sub['f0'] == f0]
        same = int((np.sign(s['mean_diff']) == prim[f0]).sum())
        per_f0[f0] = (same, len(s))
        n_same += same
        n_tot += len(s)
    return dict(item=item, n_same_sign_as_primary=n_same, n_total=n_tot,
                primary_sign={f0: float(prim[f0]) for f0 in f0_list},
                per_f0={f0: list(v) for f0, v in per_f0.items()})


def scalar_auc_rows(results, f0_list):
    import pandas as pd
    rows = []
    for res in results:
        d = dict(kind=res['kind'])
        idx, y = p2.select_windows(d, 'strict', 0)
        if len(np.unique(y)) < 2:
            continue
        for f0 in f0_list:
            for method in ('A', 'B'):
                for s in SCALARS:
                    v = res['scal'][(f0, method, s)][idx]
                    ok = np.isfinite(v)
                    if len(np.unique(y[ok])) < 2:
                        continue
                    a = p2.auc_safe(y[ok], v[ok])
                    if a is None:
                        continue
                    rows.append(dict(patient=res['subject'], method=method,
                                     f0=f0, scalar=s, auc=round(float(a), 4),
                                     auc_oracle=round(float(p2.cal(a)), 4)))
    return pd.DataFrame(rows)


def write_csv(path, df, cols=None):
    import pandas as pd
    if cols is not None:
        df = df[cols]
    df.to_csv(path, index=False)


def concat_shards(subjects, path):
    header = ('patient,file,start,kind,channel,f0,method,theta,g,'
              + ','.join(STAT_NAMES) + '\n')
    with gzip.open(path, 'wt', newline='') as out:
        out.write(header)
        for s in subjects:
            p = SHARD_DIR / f'{s}.csv.gz'
            with gzip.open(p, 'rt') as fh:
                while True:
                    buf = fh.read(1 << 22)
                    if not buf:
                        break
                    out.write(buf)
    return path.stat().st_size


# =============================================================================
# FIGURES
# =============================================================================

def make_figures(series, adf, pdf, sdf):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ---- time courses ----------------------------------------------------
    keys = sorted({k[0] for k in series})
    if keys:
        fig, axes = plt.subplots(2, max(1, len(keys) // 2), figsize=(16, 7),
                                 sharey=True)
        axes = np.atleast_1d(axes).ravel()
        for ax, w in zip(axes, keys):
            for method, col in (('B', 'tab:blue'), ('A', 'tab:red')):
                d = series.get((w, method))
                if d is None:
                    continue
                t = np.arange(len(d['pE'])) / d['fs']
                ax.plot(t, d['pE'], color=col, lw=0.7, alpha=0.85,
                        label=f'{method}: p_E')
                ax.plot(t, d['pI'], color=col, lw=0.7, ls=':', alpha=0.85,
                        label=f'{method}: p_I')
            d = series.get((w, 'A')) or series.get((w, 'B'))
            ax.axvline(BURN_IN_SEC, color='0.6', lw=0.8)
            ax.set_title(f"window {w} ({d['kind']})", fontsize=9)
            ax.set_xlabel('s')
        axes[0].set_ylabel('excitation')
        axes[0].legend(fontsize=7, ncol=2)
        fig.suptitle('PROMPT 097 - chb01 channel 1, f0 = 10 Hz, '
                     'primary cell: Method A (red) and Method B (blue)')
        fig.tight_layout()
        fig.savefig(FIG_DIR / 'timecourses.png', dpi=130)
        plt.close(fig)

    # ---- relative swing, A against B -------------------------------------
    sub = adf[(adf['quantity'] == 'rel_swing')
              & (adf['theta'] == PRIMARY_CELL[0])
              & (adf['g'] == PRIMARY_CELL[1])]
    fig, axes = plt.subplots(1, len(F0_LIST), figsize=(16, 4.2))
    for ax, f0 in zip(np.atleast_1d(axes).ravel(), F0_LIST):
        for kind, mk in (('interictal', 'o'), ('ictal', '^')):
            s = sub[(sub['f0'] == f0) & (sub['kind'] == kind)]
            piv = s.pivot_table(index='patient', columns='method',
                                values='mean').dropna()
            if piv.empty:
                continue
            ax.scatter(piv['B'], piv['A'], s=26, marker=mk, alpha=0.8,
                       label=kind)
        lim = ax.get_xlim() + ax.get_ylim()
        lo, hi = min(lim), max(lim)
        ax.plot([lo, hi], [lo, hi], color='0.5', lw=0.8)
        ax.set_title(f'f0 = {f0:g} Hz', fontsize=10)
        ax.set_xlabel('Method B')
    np.atleast_1d(axes).ravel()[0].set_ylabel('Method A')
    np.atleast_1d(axes).ravel()[0].legend(fontsize=8)
    fig.suptitle('PROMPT 097 - relative swing of p_E per patient, '
                 'primary cell (above the line = A swings more)')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'swing_A_vs_B.png', dpi=130)
    plt.close(fig)

    # ---- lag of I behind E -----------------------------------------------
    sub = adf[(adf['quantity'] == 'lag_ms')
              & (adf['theta'] == PRIMARY_CELL[0])
              & (adf['g'] == PRIMARY_CELL[1])
              & (adf['kind'].isin(['interictal', 'ictal']))]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    w = 0.2
    for j, (method, kind) in enumerate([('A', 'interictal'), ('A', 'ictal'),
                                        ('B', 'interictal'), ('B', 'ictal')]):
        vals, errs = [], []
        for f0 in F0_LIST:
            s = sub[(sub['f0'] == f0) & (sub['method'] == method)
                    & (sub['kind'] == kind)]['mean']
            vals.append(float(s.mean()) if len(s) else np.nan)
            errs.append(float(s.std(ddof=1)) if len(s) > 1 else 0.0)
        ax.bar(np.arange(len(F0_LIST)) + (j - 1.5) * w, vals, w, yerr=errs,
               capsize=2, label=f'{method}, {kind}')
    ax.set_xticks(np.arange(len(F0_LIST)))
    ax.set_xticklabels([f'{f:g} Hz' for f in F0_LIST])
    ax.set_ylabel('lag of p_I behind p_E (ms)')
    ax.axhline(0, color='0.4', lw=0.8)
    ax.legend(fontsize=8)
    ax.set_title('PROMPT 097 - lag by method, frequency and window kind '
                 '(primary cell, patient mean +/- SD)')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'lag_by_method.png', dpi=130)
    plt.close(fig)


# =============================================================================
# SUMMARY
# =============================================================================

def write_summary(tests, adf, pdf, gdf, sdf):
    import pandas as pd
    L = []
    a = L.append
    a('# PROMPT 097 - Fed E/I unit, stage 1: one channel, two qubits, '
      'two ways of routing the signal')
    a('')
    a(f"**Generated:** {tests['generated'][:10]}")
    a('**Script:** `scripts/prompt097_fed_ei_unit.py`')
    a('**Depends on:** P2REV-02 (window plan and preprocessing); '
      'PROMPT 095 (window rebuild and guard 1)')
    a('')
    a('One unit is one EEG channel with an excitatory qubit E and an '
      'inhibitory qubit I. Each sample pushes the unit and the state builds '
      'over the window. For sample $n$ with value $x_n$ and '
      '$\\varphi_n = 2\\pi f_0 n / f_s$ the pump is')
    a('')
    a('$$R_n = \\begin{pmatrix} \\cos\\frac{\\eta x_n}{2} & '
      '-i e^{-i\\varphi_n}\\sin\\frac{\\eta x_n}{2} \\\\ '
      '-i e^{i\\varphi_n}\\sin\\frac{\\eta x_n}{2} & '
      '\\cos\\frac{\\eta x_n}{2}\\end{pmatrix}$$')
    a('')
    a('applied to E only (Method B) or to E and to I (Method A), then E '
      'drives I, I pushes back on E, and both leak:')
    a('')
    a('$$U_{EI} = |0\\rangle\\langle 0|_E \\otimes \\mathbb{1} + '
      '|1\\rangle\\langle 1|_E \\otimes R_y(\\theta), \\qquad '
      'K_0 = \\mathbb{1} \\otimes |0\\rangle\\langle 0|_I + '
      '\\begin{pmatrix} 1 & 0 \\\\ 0 & \\sqrt{1-g}\\end{pmatrix} \\otimes '
      '|1\\rangle\\langle 1|_I, \\qquad '
      'K_1 = \\begin{pmatrix} 0 & \\sqrt{g} \\\\ 0 & 0 \\end{pmatrix} '
      '\\otimes |1\\rangle\\langle 1|_I$$')
    a('')
    s = tests['settings']
    a(f"Conventions: {tests['n_patients']} patients, "
      f"{tests['guard1']['n_windows']} windows, 8 channels, "
      f"$\\gamma$ = {s['gamma']}, $f_0$ = "
      + ', '.join(f"{f:g}" for f in s['f0']) + ' Hz, '
      f"$\\theta, g \\in \\{{0.1, 0.2, 0.4\\}}$ with primary cell "
      f"$\\theta = g = {PRIMARY_CELL[0]}$, burn-in {s['burn_in_sec']} s, "
      'exact 4x4 density-matrix simulation, no fitting and no classifier.')
    a('')
    a('---')
    a('')
    a('## Guards')
    a('')
    g1 = tests['guard1']
    a(f"**Guard 1 - same windows as P2REV-02.** PROMPT 095's rebuild and "
      f"guard 1, by import: {g1['n_windows']} windows rebuilt from the EDFs, "
      f"largest absolute difference between the recomputed 8x8 Ledoit-Wolf "
      f"covariance and the cached row {g1['max_abs_cov_diff']:.3e} "
      f"(tolerance 1e-10), {g1['meta_mismatches']} metadata mismatches, "
      f"{g1['n_patients']} patients.")
    a('')
    g2 = tests['guard2']
    worst = max(v['trace_err'] for v in g2['per_step'].values())
    least = min(v['min_eig'] for v in g2['per_step'].values())
    a(f"**Guard 2 - valid operations.** On {g2['n_density_matrices']} random "
      f"two-qubit density matrices the worst trace error over the four steps "
      f"is {worst:.3e} (tolerance 1e-12) and the smallest eigenvalue is "
      f"{least:.3e} (floor -1e-12). During the full run the worst trace "
      f"error was {tests['run']['worst_trace_err']:.3e} and the smallest "
      f"eigenvalue {tests['run']['min_eig']:.3e}.")
    a('')
    g3 = tests['guard3']
    a(f"**Guard 3 - resonance reference.** Couplings off, $f_0$ = 10 Hz, "
      f"$\\eta$ = 0.02, $\\gamma$ = 0.02, input $\\sqrt{{2}}\\sin(2\\pi f t)$ "
      f"for 20 s at 256 Hz: mean $p_E$ over the last 10 s is "
      f"{g3['on']['mean_pE_tail']:.6f} at $f$ = 10 Hz "
      f"(reference 0.245 +/- 0.005) and {g3['off']['mean_pE_tail']:.3e} at "
      f"$f$ = 20 Hz (below 0.002). $p_I$ stays exactly 0.")
    a('')
    g4 = tests['guard4']
    a('**Guard 4 - calibration reached.** One $\\eta$ per frequency by '
      'bisection on the mean uncoupled $p_E$ over all interictal windows and '
      'all 8 channels, target 0.20 +/- 0.005:')
    a('')
    a('| $f_0$ (Hz) | $\\eta$ | mean uncoupled $p_E$ | bisection rounds |')
    a('|---|---|---|---|')
    for f0 in F0_LIST:
        a(f"| {f0:g} | {g4['eta'][str(f0)]:.6f} | "
          f"{g4['mean_pE'][str(f0)]:.4f} | {g4['rounds'][str(f0)]} |")
    a('')
    g5 = tests['guard5']
    a(f"**Guard 5 - methods differ only by the one wire.** Method A's code "
      f"path with the pump on I disabled against Method B on "
      f"{g5['n_windows']} windows ({g5['n_series']} series): largest "
      f"absolute difference {g5['worst']:.3e} (tolerance 1e-12).")
    a('')
    a('## Pre-declared items')
    a('')
    a('Per patient, each quantity is averaged over that patient\'s '
      'interictal windows and the 8 channels at the primary cell, then A '
      'minus B is taken paired over patients (2000-resample bootstrap CI, '
      'rng 42; Wilcoxon exact with Pratt; rank-biserial).')
    for item in ('U1', 'U2', 'U3'):
        a('')
        a(f"### {ITEM_LABEL[item]}")
        a('')
        a('| $f_0$ (Hz) | mean A | mean B | A - B | 95 % CI | Wilcoxon p | '
          '$r_{rb}$ | verdict |')
        a('|---|---|---|---|---|---|---|---|')
        rows = pdf[(pdf['item'] == item) & (pdf['prespecified'] == 1)]
        for _, r in rows.sort_values('f0').iterrows():
            a(f"| {r['f0']:g} | {r['mean_A']:.4f} | {r['mean_B']:.4f} | "
              f"{r['mean_diff']:+.4f} | [{r['ci_lo']:+.4f}, "
              f"{r['ci_hi']:+.4f}] | {r['wilcoxon_p']:.4g} | "
              f"{r['rank_biserial']:+.3f} | {r['verdict']} |")
        v = tests[item]
        a('')
        a(f"**Verdict {item}: {v['overall']}** "
          f"(A less stable at {v['n_A_less_stable']} of "
          f"{len(F0_LIST)} frequencies, B less stable at "
          f"{v['n_B_less_stable']}).")
    a('')
    a('## Ictal windows, same three comparisons (no verdict)')
    a('')
    a('| item | $f_0$ (Hz) | mean A | mean B | A - B | 95 % CI | '
      'Wilcoxon p |')
    a('|---|---|---|---|---|---|---|')
    for item in ('U1', 'U2', 'U3'):
        rows = pdf[(pdf['item'] == item) & (pdf['kind'] == 'ictal')
                   & (pdf['theta'] == PRIMARY_CELL[0])
                   & (pdf['g'] == PRIMARY_CELL[1])]
        for _, r in rows.sort_values('f0').iterrows():
            a(f"| {item} | {r['f0']:g} | {r['mean_A']:.4f} | "
              f"{r['mean_B']:.4f} | {r['mean_diff']:+.4f} | "
              f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | "
              f"{r['wilcoxon_p']:.4g} |")
    a('')
    a('## Grid agreement')
    a('')
    a('| item | combinations agreeing in sign with the primary cell | '
      'of |')
    a('|---|---|---|')
    for _, r in gdf.iterrows():
        a(f"| {r['item']} | {r['n_same_sign_as_primary']} | "
          f"{r['n_total']} |")
    a('')
    a('## Descriptive')
    a('')
    a('Mean excitation by method, frequency and window kind at the primary '
      'cell (patient mean; the calibration level is 0.20 with the couplings '
      'off):')
    a('')
    a('| $f_0$ (Hz) | kind | $p_E$ A | $p_E$ B | $p_I$ A | $p_I$ B |')
    a('|---|---|---|---|---|---|')
    prim = adf[(adf['theta'] == PRIMARY_CELL[0])
               & (adf['g'] == PRIMARY_CELL[1])]
    for f0 in F0_LIST:
        for kind in ('interictal', 'ictal', 'preictal'):
            def mv(q, m):
                s = prim[(prim['f0'] == f0) & (prim['kind'] == kind)
                         & (prim['quantity'] == q)
                         & (prim['method'] == m)]['mean']
                return float(s.mean()) if len(s) else float('nan')
            a(f"| {f0:g} | {kind} | {mv('mean_pE', 'A'):.4f} | "
              f"{mv('mean_pE', 'B'):.4f} | {mv('mean_pI', 'A'):.4f} | "
              f"{mv('mean_pI', 'B'):.4f} |")
    a('')
    def pe(f0, kind, m):
        q = prim[(prim['f0'] == f0) & (prim['kind'] == kind)
                 & (prim['quantity'] == 'mean_pE')
                 & (prim['method'] == m)]['mean']
        return float(q.mean()) if len(q) else float('nan')
    a('Push-back lowers mean $p_E$ below the 0.20 calibration level by '
      + ', '.join(f"{f0:g} Hz: {CAL_TARGET - pe(f0, 'interictal', 'A'):.4f} "
                  f"(A) and {CAL_TARGET - pe(f0, 'interictal', 'B'):.4f} (B)"
                  for f0 in F0_LIST)
      + ' on interictal windows at the primary cell.')
    a('')
    a('Lag of $p_I$ behind $p_E$ in ms (positive = I behind E), primary '
      'cell, interictal:')
    a('')
    a('| $f_0$ (Hz) | Method A | Method B |')
    a('|---|---|---|')
    for f0 in F0_LIST:
        def lv(m):
            s = prim[(prim['f0'] == f0) & (prim['kind'] == 'interictal')
                     & (prim['quantity'] == 'lag_ms')
                     & (prim['method'] == m)]['mean']
            return float(s.mean()) if len(s) else float('nan')
        a(f"| {f0:g} | {lv('A'):+.2f} | {lv('B'):+.2f} |")
    a('')
    a('Per-patient AUC of the unfitted scalars (ictal against interictal, '
      'strict labelling, seed 0, mean over patients; descriptive only):')
    a('')
    a('| scalar | method | ' + ' | '.join(f'{f:g} Hz' for f in F0_LIST)
      + ' |')
    a('|---|---|' + '---|' * len(F0_LIST))
    for s in SCALARS:
        for m in ('A', 'B'):
            cells = []
            for f0 in F0_LIST:
                q = sdf[(sdf['scalar'] == s) & (sdf['method'] == m)
                        & (sdf['f0'] == f0)]['auc']
                cells.append(f'{q.mean():.4f}' if len(q) else '-')
            a(f'| {s} | {m} | ' + ' | '.join(cells) + ' |')
    a('')
    a('## Figures')
    a('')
    a('- `figures/timecourses.png` - chb01 channel 1 at $f_0$ = 10 Hz, '
      'primary cell: three interictal and three ictal windows under A and '
      'under B.')
    a('- `figures/swing_A_vs_B.png` - per-patient relative swing, A against '
      'B, by frequency.')
    a('- `figures/lag_by_method.png` - lag of I behind E by method, '
      'frequency and kind.')
    a('')
    a(f"Runtime {tests['runtime_s']:.0f} s.")
    a('')
    (OUT_DIR / 'SUMMARY.md').write_text('\n'.join(L) + '\n',
                                        encoding='utf-8')


# =============================================================================
# MAIN
# =============================================================================

def make_runner(jobs: int):
    from joblib import Parallel, delayed
    P = Parallel(n_jobs=jobs, backend='loky')

    def run(fn, items):
        return P(delayed(fn)(it) for it in items)
    return run


def detail_windows(subject: str):
    """The first three interictal and first three ictal windows of one
    patient, in cache order."""
    k = load_meta(subject)['kind'].astype(int)
    idx = (list(np.where(k == p2.KIND_INTER)[0][:3])
           + list(np.where(k == p2.KIND_ICTAL)[0][:3]))
    return [int(i) for i in idx]


def fail(tests, which, payload):
    tests[which] = payload
    tests['stopped_at'] = which
    tests['runtime_s'] = round(tests.get('runtime_s', 0.0), 1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / 'tests.json').write_text(json.dumps(tests, indent=1,
                                                   default=str),
                                        encoding='utf-8')
    log(f'{which} FAILED - tests.json written, stopping')
    return 1


def main() -> int:
    t_run = time.time()
    ap = argparse.ArgumentParser(description='PROMPT 097 fed E/I unit')
    ap.add_argument('--subjects', type=str, default='')
    ap.add_argument('--jobs', type=int, default=-1)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--skip-build', action='store_true')
    ap.add_argument('--skip-calib', action='store_true')
    ap.add_argument('--skip-run', action='store_true')
    args = ap.parse_args()

    for d in (OUT_DIR, CACHE_DIR, SHARD_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    all_subjects = sorted(p.stem for p in p2.CACHE_DIR.glob('chb*.npz'))
    subjects = ([s.strip() for s in args.subjects.split(',') if s.strip()]
                if args.subjects else all_subjects)
    runner = make_runner(args.jobs)
    tests = dict(
        generated=f'{datetime.now():%Y-%m-%dT%H:%M:%S}',
        expectation=('Jim 2026-11-27: "i think pumping the inhibitory will '
                     'make it more unstable"'),
        prediction='Method A is less stable than Method B',
        n_patients=len(subjects), subjects=subjects, dry_run=args.dry_run,
        settings=dict(gamma=GAMMA, f0=F0_LIST, thetas=THETAS, gs=GS,
                      primary_cell=list(PRIMARY_CELL),
                      burn_in_sec=BURN_IN_SEC, ceiling=CEILING, floor=FLOOR,
                      lag_max_sec=LAG_MAX_SEC, sens_eps=SENS_EPS,
                      cal_target=CAL_TARGET, cal_tol=CAL_TOL,
                      channels=list(QUANTUM_CHANNELS)))
    log(f'{len(all_subjects)} P2REV-02 cached patients; this run uses '
        f'{len(subjects)}: {", ".join(subjects)}')

    # ---- GUARD 1 (and the window cache) ----------------------------------
    log('')
    log('GUARD 1: same windows as P2REV-02 (PROMPT 095 rebuild, by import)')
    stage = {}
    g1p = CACHE_DIR / 'guard1.json'
    if args.skip_build and g1p.exists():
        g1 = json.loads(g1p.read_text())
        log('  reusing the cached rebuild')
    else:
        t_stage = time.time()
        res = [r for r in runner(build_subject, subjects) if r]
        per = {r['subject']: r['guard1'] for r in res}
        rates = sorted({f for r in res for f in r['fs']})
        g1 = dict(n_patients=len(per),
                  n_windows=int(sum(v['n_windows'] for v in per.values())),
                  max_abs_cov_diff=float(max(v['max_abs_cov_diff']
                                             for v in per.values())),
                  meta_mismatches=int(sum(v['meta_mismatches']
                                          for v in per.values())),
                  preprocess_max_dev=float(max(v['preprocess_max_dev']
                                               for v in per.values())),
                  count_match=bool(all(v['count_match']
                                       for v in per.values())),
                  sampling_rates=rates,
                  tol=p95.GUARD1_TOL,
                  per_patient={k: v['max_abs_cov_diff']
                               for k, v in per.items()},
                  ok=bool(all(v['ok'] for v in per.values())))
        g1['seconds'] = round(time.time() - t_stage, 1)
        g1p.write_text(json.dumps(g1, indent=1), encoding='utf-8')
    log(f"  {g1['n_windows']} windows, max |cov - cached| "
        f"{g1['max_abs_cov_diff']:.3e} (tol {g1['tol']:g}), "
        f"{g1['meta_mismatches']} metadata mismatches, counts match "
        f"{g1['count_match']}, sampling rates {g1['sampling_rates']} "
        f"-> {'PASS' if g1['ok'] else 'FAIL'}")
    tests['guard1'] = g1
    tests['runtime_s'] = time.time() - t_run
    if not g1['ok']:
        return fail(tests, 'guard1', g1)

    # ---- GUARD 2 ---------------------------------------------------------
    log('')
    log('GUARD 2: valid operations on random two-qubit density matrices')
    g2 = guard_operations()
    for name, v in g2['per_step'].items():
        log(f"  {name:9s} worst trace error {v['trace_err']:.3e}, "
            f"smallest eigenvalue {v['min_eig']:.3e}")
    log(f"  -> {'PASS' if g2['ok'] else 'FAIL'}")
    tests['guard2'] = g2
    tests['runtime_s'] = time.time() - t_run
    if not g2['ok']:
        return fail(tests, 'guard2', g2)

    # ---- GUARD 3 ---------------------------------------------------------
    log('')
    log('GUARD 3: resonance reference on an artificial sine')
    g3 = guard_resonance()
    log(f"  f = 10 Hz: mean p_E over the last 10 s "
        f"{g3['on']['mean_pE_tail']:.6f} (reference 0.245 +/- 0.005)")
    log(f"  f = 20 Hz: mean p_E over the last 10 s "
        f"{g3['off']['mean_pE_tail']:.3e} (bar 0.002)")
    log(f"  max |p_I| {max(g3['on']['max_pI'], g3['off']['max_pI']):.1e}, "
        f"exactly zero {g3['pI_zero']} -> {'PASS' if g3['ok'] else 'FAIL'}")
    tests['guard3'] = g3
    tests['runtime_s'] = time.time() - t_run
    if not g3['ok']:
        return fail(tests, 'guard3', g3)

    # ---- GUARD 4: calibration -------------------------------------------
    log('')
    log('GUARD 4: calibration of eta (couplings off, target mean p_E '
        f'{CAL_TARGET} +/- {CAL_TOL})')
    stage['build'] = g1.get('seconds')
    t_guards = time.time()
    calp = OUT_DIR / 'calibration.csv'
    calj = CACHE_DIR / 'calibration.json'
    g4 = None
    if args.skip_calib and calj.exists():
        g4 = json.loads(calj.read_text())
        g4['reused'] = True
        log('  reusing the cached calibration')
    elif args.skip_calib and calp.exists():
        import pandas as pd
        c = pd.read_csv(calp)
        g4 = dict(eta={str(float(r.f0)): float(r.eta)
                       for r in c.itertuples()},
                  mean_pE={str(float(r.f0)): float(r.mean_pE_uncoupled)
                           for r in c.itertuples()},
                  rounds={str(float(r.f0)): -1 for r in c.itertuples()},
                  bracketed={str(float(r.f0)): True for r in c.itertuples()},
                  trace={}, target=CAL_TARGET, tol=CAL_TOL,
                  n_subjects=len(subjects), reused=True, ok=True)
        log('  reusing results/prompt097/calibration.csv')
    else:
        t_stage = time.time()
        cal = calibrate(subjects, runner)
        g4 = dict(seconds=round(time.time() - t_stage, 1),
                  eta={str(f): cal['eta'][f] for f in F0_LIST},
                  mean_pE={str(f): cal['mean_pE'][f] for f in F0_LIST},
                  rounds={str(f): cal['rounds'][f] for f in F0_LIST},
                  bracketed={str(f): cal['bracketed'][f] for f in F0_LIST},
                  trace={str(f): cal['trace'][f] for f in F0_LIST},
                  target=CAL_TARGET, tol=CAL_TOL, reused=False,
                  n_subjects=cal['n_subjects'], ok=cal['ok'])
    etas = {f0: (None if g4['eta'][str(f0)] is None
                 else float(g4['eta'][str(f0)])) for f0 in F0_LIST}
    for f0 in F0_LIST:
        m = g4['mean_pE'][str(f0)]
        log(f'  f0 = {f0:4g} Hz: eta = '
            + ('none' if etas[f0] is None else f'{etas[f0]:.6f}')
            + ('' if m is None else f', mean uncoupled p_E {m:.4f}')
            + f", {g4['rounds'][str(f0)]} bisection rounds")
    log(f"  -> {'PASS' if g4['ok'] else 'FAIL'}")
    if not g4.get('reused'):
        calj.write_text(json.dumps(g4, indent=1, default=str),
                        encoding='utf-8')
    stage['calibration'] = g4.get('seconds')
    tests['guard4'] = g4
    tests['runtime_s'] = time.time() - t_run
    if not g4['ok']:
        return fail(tests, 'guard4', g4)
    if not args.dry_run:
        with open(calp, 'w', newline='') as fh:
            fh.write('f0,eta,mean_pE_uncoupled\n')
            for f0 in F0_LIST:
                fh.write(f'{f0:g},{etas[f0]:.8f},'
                         f"{g4['mean_pE'][str(f0)]:.6f}\n")

    # ---- GUARD 5 ---------------------------------------------------------
    log('')
    log('GUARD 5: methods differ only by the one wire')
    g5 = guard_one_wire(subjects[0], etas[10.0])
    log(f"  {g5['subject']}, {g5['n_windows']} windows: max |A(no pump on I) "
        f"- B| = {g5['worst']:.3e} (tol {G5_TOL:g}) "
        f"-> {'PASS' if g5['ok'] else 'FAIL'}")
    tests['guard5'] = g5
    tests['runtime_s'] = time.time() - t_run
    if not g5['ok']:
        return fail(tests, 'guard5', g5)

    # ---- THE RUN ---------------------------------------------------------
    fig_subject = 'chb01' if 'chb01' in subjects else subjects[0]
    cells = [PRIMARY_CELL] if args.dry_run else CELLS
    log('')
    log(f'running {len(subjects)} patients x {len(F0_LIST)} frequencies x '
        f'2 methods x {len(cells)} cells')
    t_sim = time.time()
    runj = CACHE_DIR / 'run_meta.json'
    if args.skip_run and (CACHE_DIR / 'run.pkl').exists():
        with open(CACHE_DIR / 'run.pkl', 'rb') as fh:
            results = pickle.load(fh)
        log('  reusing the cached run')
        reused_run = json.loads(runj.read_text()) if runj.exists() else None
    else:
        reused_run = None
        jobs = [(s, etas, cells, F0_LIST,
                 detail_windows(s) if s == fig_subject else [])
                for s in subjects]
        results = [r for r in runner(run_subject, jobs) if r]
        if not args.dry_run:
            with open(CACHE_DIR / 'run.pkl', 'wb') as fh:
                pickle.dump(results, fh, protocol=4)
    sim_s = time.time() - t_sim
    tests['run'] = dict(
        n_rows=int(sum(r['n_rows'] for r in results)),
        worst_trace_err=float(max(r['worst_trace_err'] for r in results)),
        min_eig=float(min(r['min_eig'] for r in results)),
        seconds=round(sim_s, 1), cells=[list(c) for c in cells],
        eig_every=EIG_EVERY, win_chunk=WIN_CHUNK,
        patient_seconds={r['subject']: round(r['seconds'], 1)
                         for r in results})
    if reused_run is not None:
        tests['run']['seconds'] = reused_run['seconds']
        tests['run']['patient_seconds'] = reused_run['patient_seconds']
    elif not args.dry_run:
        runj.write_text(json.dumps(tests['run'], indent=1), encoding='utf-8')
    stage['guards_2_3_5'] = round(t_sim - t_guards
                                  - (g4.get('seconds') or 0.0), 1)
    stage['simulation'] = tests['run']['seconds']
    log(f"  {tests['run']['n_rows']} rows in {sim_s:.0f}s; worst trace "
        f"error {tests['run']['worst_trace_err']:.3e}, smallest eigenvalue "
        f"{tests['run']['min_eig']:.3e}")

    if args.dry_run:
        _dry_run_report(results, etas, g1, g2, g3, g4, g5)
        log(f'dry run done in {time.time() - t_run:.0f}s')
        return 0

    # ---- ANALYSIS --------------------------------------------------------
    import pandas as pd
    log('')
    log('analysis')
    t_analysis = time.time()
    adf = agg_frame(results)
    parts = []
    for item in ('U1', 'U2', 'U3'):
        use = cells if item != 'U3' else [PRIMARY_CELL]
        for kind in ('interictal', 'ictal'):
            parts.append(paired_rows(adf, item, kind, use, F0_LIST))
    pdf = pd.concat(parts, ignore_index=True)
    for item in ('U1', 'U2', 'U3'):
        rows = pdf[(pdf['item'] == item) & (pdf['prespecified'] == 1)]
        verdict, n_a, n_b = overall_verdict(rows)
        tests[item] = dict(
            quantity=ITEM_QUANTITY[item], label=ITEM_LABEL[item],
            overall=verdict, n_A_less_stable=n_a, n_B_less_stable=n_b,
            per_f0=[dict(f0=float(r['f0']), mean_A=round(r['mean_A'], 6),
                         mean_B=round(r['mean_B'], 6),
                         mean_diff=round(r['mean_diff'], 6),
                         ci_lo=round(r['ci_lo'], 6),
                         ci_hi=round(r['ci_hi'], 6),
                         wilcoxon_p=float(r['wilcoxon_p']),
                         rank_biserial=round(r['rank_biserial'], 4),
                         n_patients=int(r['n_patients']),
                         verdict=r['verdict'])
                    for _, r in rows.sort_values('f0').iterrows()])
        log(f"  {item} ({ITEM_QUANTITY[item]}): {verdict} "
            f"(A less stable at {n_a}/{len(F0_LIST)}, B at {n_b})")
        for d in tests[item]['per_f0']:
            log(f"    f0 = {d['f0']:4g} Hz: A {d['mean_A']:.4f} vs B "
                f"{d['mean_B']:.4f}, diff {d['mean_diff']:+.4f} "
                f"[{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}], p "
                f"{d['wilcoxon_p']:.4g}, r_rb {d['rank_biserial']:+.3f} "
                f"-> {d['verdict']}")
    gdf = pd.DataFrame([grid_agreement(pdf, it, F0_LIST)
                        for it in ('U1', 'U2')])
    gdf['per_f0'] = gdf['per_f0'].apply(
        lambda d: ' '.join(f'{k:g}Hz:{v[0]}/{v[1]}' for k, v in d.items()))
    gdf['primary_sign'] = gdf['primary_sign'].apply(
        lambda d: ' '.join(f'{k:g}Hz:{v:+.0f}' for k, v in d.items()))
    tests['grid_agreement'] = gdf.to_dict('records')
    for _, r in gdf.iterrows():
        log(f"  grid agreement {r['item']}: "
            f"{r['n_same_sign_as_primary']} of {r['n_total']} "
            f"({r['per_f0']})")
    sdf = scalar_auc_rows(results, F0_LIST)

    log('')
    log('writing tables')
    rnd = {c: 6 for c in ('mean_A', 'mean_B', 'mean_diff', 'ci_lo', 'ci_hi',
                          'rank_biserial')}
    rnd['wilcoxon_p'] = 12
    write_csv(OUT_DIR / 'paired_tests.csv', pdf.round(rnd),
              ['item', 'kind', 'f0', 'theta', 'g', 'mean_A', 'mean_B',
               'mean_diff', 'ci_lo', 'ci_hi', 'wilcoxon_p', 'rank_biserial',
               'verdict', 'prespecified', 'n_patients'])
    write_csv(OUT_DIR / 'grid_agreement.csv', gdf,
              ['item', 'n_same_sign_as_primary', 'n_total', 'per_f0',
               'primary_sign'])
    write_csv(OUT_DIR / 'scalar_auc.csv', sdf,
              ['patient', 'method', 'f0', 'scalar', 'auc', 'auc_oracle'])
    adf.round(8).to_csv(OUT_DIR / 'patient_means.csv.gz', index=False)
    size = concat_shards([r['subject'] for r in results],
                         OUT_DIR / 'unit_stats.csv.gz')
    tests['unit_stats_bytes'] = int(size)
    log(f"  unit_stats.csv.gz {size / 2**20:.1f} MB, "
        f"{tests['run']['n_rows']} rows")

    series = {}
    for r in results:
        series.update(r['series'])
    make_figures(series, adf, pdf, sdf)
    stage['analysis'] = round(time.time() - t_analysis, 1)
    tests['stage_seconds'] = stage
    tests['runtime_s'] = round(sum(v for v in stage.values() if v), 1)
    tests['wall_seconds_this_invocation'] = round(time.time() - t_run, 1)
    (OUT_DIR / 'tests.json').write_text(
        json.dumps(tests, indent=1, default=str), encoding='utf-8')
    write_summary(tests, adf, pdf, gdf, sdf)
    log(f"done in {tests['runtime_s']:.0f}s")
    return 0


def _dry_run_report(results, etas, g1, g2, g3, g4, g5):
    log('')
    log('=' * 78)
    log('DRY RUN REPORT (chb01 only, primary cell theta = g = 0.2)')
    log('=' * 78)
    log(f"guard 1: {g1['n_windows']} windows, max |cov - cached| "
        f"{g1['max_abs_cov_diff']:.3e}, {g1['meta_mismatches']} metadata "
        f"mismatches -> {'PASS' if g1['ok'] else 'FAIL'}")
    log(f"guard 2: worst trace error "
        f"{max(v['trace_err'] for v in g2['per_step'].values()):.3e}, "
        f"smallest eigenvalue "
        f"{min(v['min_eig'] for v in g2['per_step'].values()):.3e} "
        f"-> {'PASS' if g2['ok'] else 'FAIL'}")
    log(f"guard 3: mean p_E {g3['on']['mean_pE_tail']:.6f} at 10 Hz, "
        f"{g3['off']['mean_pE_tail']:.3e} at 20 Hz, p_I exactly 0 "
        f"{g3['pI_zero']} -> {'PASS' if g3['ok'] else 'FAIL'}")
    log(f"guard 4: {'PASS' if g4['ok'] else 'FAIL'}")
    log(f"guard 5: max |A(no pump on I) - B| {g5['worst']:.3e} "
        f"-> {'PASS' if g5['ok'] else 'FAIL'}")
    log('')
    log('calibrated eta (on this dry run\'s interictal windows only):')
    for f0 in F0_LIST:
        log(f"  f0 = {f0:4g} Hz: eta = {etas[f0]:.6f}, mean uncoupled p_E "
            f"{g4['mean_pE'][str(f0)]:.4f}")
    log('')
    log('channel 1, f0 = 10 Hz, primary cell:')
    log(f"{'kind':11s} {'window':>6s} {'start':>8s}  "
        f"{'A mean p_E':>10s} {'A mean p_I':>10s} {'A rel swing':>11s}  "
        f"{'B mean p_E':>10s} {'B mean p_I':>10s} {'B rel swing':>11s}")
    for res in results:
        rows = [d for d in res['detail'] if d['f0'] == 10.0]
        by = {}
        for d in rows:
            by.setdefault(d['window'], {})[d['method']] = d
        for w in sorted(by):
            a, b = by[w].get('A'), by[w].get('B')
            if a is None or b is None:
                continue
            log(f"{a['kind']:11s} {w:6d} {a['start']:8.1f}  "
                f"{a['mean_pE']:10.4f} {a['mean_pI']:10.4f} "
                f"{a['rel_swing']:11.4f}  "
                f"{b['mean_pE']:10.4f} {b['mean_pI']:10.4f} "
                f"{b['rel_swing']:11.4f}")
    log('')
    log(f"worst trace error over the dry run "
        f"{max(r['worst_trace_err'] for r in results):.3e}, smallest "
        f"eigenvalue {min(r['min_eig'] for r in results):.3e}")
    log('=' * 78)


if __name__ == '__main__':
    raise SystemExit(main())
