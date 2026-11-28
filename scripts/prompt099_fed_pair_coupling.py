#!/usr/bin/env python3
"""
================================================================================
PROMPT 099 - Fed E/I units, coupled in pairs: sharing, restraining, and both
================================================================================

Two EEG channels, each with its own fed E/I unit from PROMPT 097 (Method A
wiring, primary cell theta = g = 0.2). Two wires are added between the
channels and each is switched on and off:

    condition   sharing   restraining
    C1          off       off
    C2          on        off
    C3          off       on
    C4          on        on

Sharing passes excitation back and forth between the two excitatory qubits.
Restraining lets each channel's inhibitory qubit push back on the other
channel's excitatory qubit. All 28 channel pairs are run at the four unit
frequencies, and the readings are scored as classifier features against a
classical twin.

This prompt is exploratory. There is no pass or fail apart from the guards and
there are no Verdict lines. A pattern found here is a lead; it becomes a
result only when a later prompt pre-declares it and tests it.

--------------------------------------------------------------------------------
EXPECTATION BLOCK  (written into this script before it was run)
--------------------------------------------------------------------------------

    Jim's stated expectation (2026-11-28): "my expectation is mostly just
    looking for measurable patterns in the data, the specific dynamics are
    hard to predict"

--------------------------------------------------------------------------------
THE PAIR, EXACTLY
--------------------------------------------------------------------------------

Qubit order is E1, I1, E2, I2 (channel 1's pair, then channel 2's), so an
operator on qubit q is embedded with identities on the other three and the
basis is |E1 I1 E2 I2> with |1> excited. Every window starts in the ground
state. For sample n, with channel values x1_n and x2_n, the six steps are
applied in this order. Steps 1 to 3 and 6 are PROMPT 097's operations,
imported.

    1. Pump (Method A). R_n(eta x1_n) on E1 and on I1; R_n(eta x2_n) on E2 and
       on I2. R_n and its rotating axis phi_n = 2 pi f0 n / fs are PROMPT
       097's, with one shared phi_n for all four qubits. eta is PROMPT 097's
       calibrated value for the frequency, read at full precision from its
       cache/calibration.json.
    2. E drives I, within each channel. Controlled rotation with theta = 0.2:
       E1 onto I1, E2 onto I2.
    3. Push-back, within each channel. I1-controlled leak on E1, I2-controlled
       leak on E2, strength g = 0.2.
    4. Sharing (C2 and C4 only).

           U_share = exp[-i J / 2 (X_E1 X_E2 + Y_E1 Y_E2)],   J = 0.05

    5. Restraining (C3 and C4 only). I1-controlled leak on E2, then
       I2-controlled leak on E1, each of strength g_x = 0.2. Same Kraus form
       as step 3 with the control and the target on different channels.
    6. Leak. Amplitude damping gamma = 0.05 on all four qubits.

J and g_x are fixed values chosen by the architect from a check on artificial
input. They are not tuned on EEG.

Steps 2 to 6 do not depend on the sample, so they are composed once per
condition into a single 256x256 superoperator acting on vec(rho) (row-major,
so K rho K^dagger becomes kron(K, conj(K))). Only the pump is data-dependent;
it is a tensor product of four 2x2 rotations and is applied as a batch of
16x16 unitaries. The simulation is vectorised over (window, pair).

--------------------------------------------------------------------------------
READINGS  (means over time after the 2 s burn-in)
--------------------------------------------------------------------------------

    the four levels p_E1, p_I1, p_E2, p_I2;
    in-step:  1/2 <X_E1 X_E2 + Y_E1 Y_E2>
    lead:     1/2 <X_E1 Y_E2 - Y_E1 X_E2>
    joint:    <n_E1 n_E2> - p_E1 p_E2, with n = 1 when the qubit is excited

Pairs are ordered with the lower channel index first, so the sign of lead has
a fixed meaning. C1 has no wire between the channels, so its state is a
product of two PROMPT 097 units; it is computed from two two-qubit
simulations, with the in-step and lead readings formed from the single-qubit
coherences. Guard 4 checks that shortcut against the full four-qubit run.

--------------------------------------------------------------------------------
THE CLASSICAL TWIN  (rung 0 of PROMPT 098)
--------------------------------------------------------------------------------

For each channel k, PROMPT 098's recursion

    a_n = sqrt(1 - gamma) (a_{n-1} + x_n exp(-i phi_n)),   a_{-1} = 0

with the leak applied after the input is added. For each pair and frequency
the twin's readings are the means after burn-in of |a1_n|^2, |a2_n|^2,
Re(a1_n conj(a2_n)) and Im(a1_n conj(a2_n)): the band power of each channel
and the in-step and lead parts of the covariance between them, in the band
the unit listens to. Also, per window and frequency, the 8x8 Hermitian matrix
mean_n(a_j conj(a_k)) written as a 16x16 real symmetric matrix - the band
covariance.

--------------------------------------------------------------------------------
GUARDS
--------------------------------------------------------------------------------

    1. PROMPT 097's guards 1, 2 and 3, by import.
    2. New operations are valid: on 1000 random four-qubit density matrices,
       steps 4 and 5 each preserve the trace to 1e-12 and leave the smallest
       eigenvalue above -1e-12. The worst trace error is tracked over the full
       run.
    3. C1 reproduces PROMPT 097: p_E and p_I of each channel under C1 equal
       PROMPT 097's Method A primary-cell per-patient means, rounded as
       PROMPT 098's guard 2 did.
    4. C1 is a product: on 20 windows and 3 pairs the four-qubit simulation
       with both wires off equals the product-state shortcut to 1e-10 on all
       seven readings, and the joint reading is zero to 1e-10.
    5. Twin is the small-pump limit: on 50 windows, one pair, eta = 1e-3,
       couplings and wires off, the C1 in-step and lead readings divided by
       (eta/2)^2 equal the twin's Re and Im readings within 1 % relative (or
       absolute 1e-3 of the band power where the reading is near zero). The
       1/2 (XX + YY) normalisation of the quantum readings puts a factor of 2
       between the two sides; it is reported both ways.
    6. Architect's reference values on a fixed artificial input, reproduced
       before any EEG is touched.

Everything is seeded from zlib.crc32; hash() is never used. BLAS is pinned to
one thread per worker. results/prompt097 and results/prompt098 are read,
never written.

Usage:
    python scripts/prompt099_fed_pair_coupling.py [--subjects chb01,...]
        [--dry-run] [--jobs N] [--skip-run] [--skip-score]
"""

from __future__ import annotations

import argparse
import gzip
import json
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

import p2rev02_classical_rerun as p2               # noqa: E402
import prompt095_phase_pairing as p95              # noqa: E402
import prompt097_fed_ei_unit as u                  # noqa: E402
import prompt098_matched_and_twin as t98           # noqa: E402
from sagemaker.train_full_cohort import QUANTUM_CHANNELS   # noqa: E402

OUT_DIR = PROJECT_ROOT / 'results' / 'prompt099'
CACHE_DIR = OUT_DIR / 'cache'
SHARD_DIR = CACHE_DIR / 'shards'
FIG_DIR = OUT_DIR / 'figures'
P097_DIR = PROJECT_ROOT / 'results' / 'prompt097'

# ---- imported from PROMPT 097 / 098, not redefined -------------------------
N_CH = u.N_CH
GAMMA = u.GAMMA
F0_LIST = list(u.F0_LIST)
PRIMARY_CELL = u.PRIMARY_CELL
BURN_IN_SEC = u.BURN_IN_SEC
KIND_NAME = u.KIND_NAME
LOG_FLOOR = t98.LOG_FLOOR
G3_REF_DECIMALS = t98.G2_REF_DECIMALS

# ---- the two new wires -----------------------------------------------------
J_SHARE = 0.05
G_CROSS = 0.2
CONDITIONS = ['C1', 'C2', 'C3', 'C4']
COND_WIRES = {'C1': (False, False), 'C2': (True, False),
              'C3': (False, True), 'C4': (True, True)}
COND_LABEL = {'C1': 'both wires off', 'C2': 'sharing on',
              'C3': 'restraining on', 'C4': 'both wires on'}
QUANTUM_CONDITIONS = ['C2', 'C3', 'C4']    # C1 comes from the shortcut

Q_E1, Q_I1, Q_E2, Q_I2 = 0, 1, 2, 3

READINGS = ['pE1', 'pI1', 'pE2', 'pI2', 'in_step', 'lead', 'joint']
LEVELS = ['pE1', 'pI1', 'pE2', 'pI2']
READING_LABEL = {'pE1': 'p_E1', 'pI1': 'p_I1', 'pE2': 'p_E2',
                 'pI2': 'p_I2', 'in_step': 'in-step', 'lead': 'lead',
                 'joint': 'joint'}
TWIN_READINGS = ['bp1', 'bp2', 'cross_re', 'cross_im']

PAIRS = [(a, b) for a in range(N_CH) for b in range(a + 1, N_CH)]
N_PAIRS = len(PAIRS)
PAIR_A = np.array([p[0] for p in PAIRS], int)
PAIR_B = np.array([p[1] for p in PAIRS], int)

WIN_BLOCK = 10                     # windows per worker job (load balance)
PAIR_CHUNK = 2                     # windows per four-qubit batch: 56 rows.
#   The readings do not depend on how rows are batched (every row evolves
#   independently), but the batch size decides whether a worker's state and
#   superoperator stay in cache. Measured with all 24 workers busy, 56 rows
#   give 697,000 row-steps per second against 213,000 at 560 rows.
EIG_EVERY = 1024                   # samples between eigenvalue checks

# ---- analysis --------------------------------------------------------------
LABELLINGS = ['strict', 'original']        # strict primary
SEEDS = list(range(10))
FEATURE_SETS = ['T0', 'T0-TS', 'C1', 'C2', 'C3', 'C4']
DIMS = ['full', str(36)]
PCA_DIM = 36
COMPARISONS = [('C1 - T0', 'C1', 'T0'),
               ('C2 - C1', 'C2', 'C1'),
               ('C3 - C1', 'C3', 'C1'),
               ('C4 - C1', 'C4', 'C1'),
               ('C4 - T0', 'C4', 'T0'),
               ('C4 - T0-TS', 'C4', 'T0-TS')]
P2REV02_LDA_BAR = 0.774
P095_SHIFTED_BACK = 0.848
WIRE_EFFECTS = [('c2_minus_c1', ('C2', 1.0), ('C1', -1.0)),
                ('c3_minus_c1', ('C3', 1.0), ('C1', -1.0)),
                ('c4_minus_c1', ('C4', 1.0), ('C1', -1.0)),
                ('interaction', ('C4', 1.0), ('C2', -1.0), ('C3', -1.0),
                 ('C1', 1.0))]

# ---- guards ----------------------------------------------------------------
G2_N_DM = 1000
G2_TRACE_TOL = 1e-12
G2_EIG_TOL = -1e-12
G3_TOL = 1e-9
G4_N_WINDOWS = 20
G4_PAIRS = [(0, 1), (0, 7), (3, 5)]
G4_TOL = 1e-10
G5_N_WINDOWS = 50
G5_ETA = 1e-3
G5_PAIR = (0, 1)
G5_REL_TOL = 0.01
G5_ABS_FRAC = 1e-3
G6_F0 = 10.0
G6_ETA = 0.256
G6_BURN = 512
G6_N = 5120
G6_FS = 256
G6_TOL = 0.002
G6_KEYS = ['pE1', 'pI1', 'pE2', 'pI2', 'in_step', 'lead']
G6_REF = {
    'C1': dict(pE1=0.105, pI1=0.249, pE2=0.102, pI2=0.237,
               in_step=+0.019, lead=+0.028),
    'C2': dict(pE1=0.113, pI1=0.252, pE2=0.090, pI2=0.230,
               in_step=+0.022, lead=+0.014),
    'C3': dict(pE1=0.087, pI1=0.237, pE2=0.084, pI2=0.225,
               in_step=+0.016, lead=+0.026),
    'C4': dict(pE1=0.093, pI1=0.239, pE2=0.073, pI2=0.218,
               in_step=+0.018, lead=+0.015),
}
COST_RULE_HOURS = 12.0

I2 = np.eye(2)
P0 = np.array([[1.0, 0.0], [0.0, 0.0]])
P1 = np.array([[0.0, 0.0], [0.0, 1.0]])
PX = np.array([[0.0, 1.0], [1.0, 0.0]])
PY = np.array([[0.0, -1j], [1j, 0.0]])


def log(msg=''):
    print(f'{datetime.now():%H:%M:%S} | {msg}', flush=True)


def crc_seed(*parts) -> int:
    return p95.crc_seed(*parts)


# =============================================================================
# FOUR-QUBIT OPERATORS  (steps 1 to 3 and 6 are PROMPT 097's, embedded)
# =============================================================================

def q4(op: np.ndarray, qubit: int) -> np.ndarray:
    """A 2x2 operator on one of the four qubits, identities elsewhere."""
    mats = [I2, I2, I2, I2]
    mats[qubit] = op
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def ch1(K: np.ndarray) -> np.ndarray:
    """A 4x4 operator on (E1, I1)."""
    return np.kron(K, np.eye(4))


def ch2(K: np.ndarray) -> np.ndarray:
    """A 4x4 operator on (E2, I2)."""
    return np.kron(np.eye(4), K)


def u_share(j: float) -> np.ndarray:
    """Step 4: exp(-i J / 2 (X_E1 X_E2 + Y_E1 Y_E2))."""
    from scipy.linalg import expm
    H = (q4(PX, Q_E1) @ q4(PX, Q_E2)) + (q4(PY, Q_E1) @ q4(PY, Q_E2))
    return expm(-1j * float(j) / 2.0 * H)


def kraus_cross(g: float, ctrl: int, tgt: int):
    """Step 5: PROMPT 097's push-back Kraus pair with the control and the
    target on different channels.

    K0 = |0><0|_ctrl + diag(1, sqrt(1-g))_tgt |1><1|_ctrl
    K1 = [[0, sqrt(g)], [0, 0]]_tgt |1><1|_ctrl
    """
    D = np.diag([1.0, np.sqrt(1.0 - float(g))])
    Lw = np.array([[0.0, np.sqrt(float(g))], [0.0, 0.0]])
    K0 = q4(P0, ctrl) + q4(D, tgt) @ q4(P1, ctrl)
    K1 = q4(Lw, tgt) @ q4(P1, ctrl)
    return [K0, K1]


def fixed_superop4(theta: float, g: float, gamma: float, share: bool,
                   restrain: bool, j: float = J_SHARE,
                   gx: float = G_CROSS) -> np.ndarray:
    """Steps 2 to 6 composed, in the order written in the spec."""
    M = u.superop([ch1(K) for K in u.kraus_drive(theta)])
    M = u.superop([ch2(K) for K in u.kraus_drive(theta)]) @ M
    M = u.superop([ch1(K) for K in u.kraus_pushback(g)]) @ M
    M = u.superop([ch2(K) for K in u.kraus_pushback(g)]) @ M
    if share:
        M = u.superop([u_share(j)]) @ M
    if restrain:
        M = u.superop(kraus_cross(gx, Q_I1, Q_E2)) @ M
        M = u.superop(kraus_cross(gx, Q_I2, Q_E1)) @ M
    M = u.superop([ch1(K) for K in u.kraus_damping(gamma, 0)]) @ M
    M = u.superop([ch1(K) for K in u.kraus_damping(gamma, 1)]) @ M
    M = u.superop([ch2(K) for K in u.kraus_damping(gamma, 0)]) @ M
    M = u.superop([ch2(K) for K in u.kraus_damping(gamma, 1)]) @ M
    return M


def reading_operators():
    """The seven readings as 16x16 Hermitian operators, plus the identity.

    Returned as a (256, 8) matrix W with column k equal to O_k.T raveled, so
    that for row-major vec(rho) the traces are vec(rho) @ W.
    """
    nE1, nI1 = q4(P1, Q_E1), q4(P1, Q_I1)
    nE2, nI2 = q4(P1, Q_E2), q4(P1, Q_I2)
    X1, Y1 = q4(PX, Q_E1), q4(PY, Q_E1)
    X2, Y2 = q4(PX, Q_E2), q4(PY, Q_E2)
    ops = [nE1, nI1, nE2, nI2,
           0.5 * (X1 @ X2 + Y1 @ Y2),
           0.5 * (X1 @ Y2 - Y1 @ X2),
           nE1 @ nE2,
           np.eye(16)]
    return np.column_stack([np.asarray(O, np.complex128).T.ravel()
                            for O in ops])


W_READ = reading_operators()
W_NAMES = ['pE1', 'pI1', 'pE2', 'pI2', 'in_step', 'lead', 'nn', 'trace']


def kron4_batch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Batched kron of two 4x4 blocks into 16x16."""
    n = A.shape[0]
    return (A[:, :, None, :, None] * B[:, None, :, None, :]).reshape(n, 16, 16)


# =============================================================================
# THE FOUR-QUBIT PAIR SIMULATION
# =============================================================================

def simulate_pair4(x1: np.ndarray, x2: np.ndarray, lengths: np.ndarray,
                   fs: int, eta: float, f0: float, Mt: np.ndarray,
                   burn: int, eig_every: int = EIG_EVERY):
    """One pass of a coupled pair over a batch of (window, pair) rows.

    x1, x2   (B, T) the two channels' samples, zero padded past each row's
             length; row i of x1 and row i of x2 are the same window
    Mt       the transposed composed superoperator for the condition

    Returns the seven readings as (B, 7) in the order of READINGS, the worst
    trace error and the smallest eigenvalue seen.
    """
    B, T = x1.shape
    L = np.asarray(lengths, int)
    rho = np.zeros((B, 16, 16), np.complex128)
    rho[:, 0, 0] = 1.0
    phi = 2.0 * np.pi * float(f0) * np.arange(T) / float(fs)
    e_minus = np.exp(-1j * phi)
    e_plus = np.exp(1j * phi)
    R1 = np.empty((B, 2, 2), np.complex128)
    R2 = np.empty((B, 2, 2), np.complex128)
    tot = np.zeros((B, 7), np.float64)
    cnt = np.zeros(B, np.int64)
    half_eta = 0.5 * float(eta)
    max_trace_err = 0.0
    min_eig = 1.0
    for n in range(T):
        u.pump_rotation(half_eta * x1[:, n].astype(np.float64),
                        e_minus[n], e_plus[n], R1)
        u.pump_rotation(half_eta * x2[:, n].astype(np.float64),
                        e_minus[n], e_plus[n], R2)
        U = kron4_batch(u.kron_batch(R1, R1), u.kron_batch(R2, R2))
        rho = U @ rho @ np.conj(np.swapaxes(U, 1, 2))
        rho = (rho.reshape(B, 256) @ Mt).reshape(B, 16, 16)
        v = (rho.reshape(B, 256) @ W_READ).real
        err = float(np.max(np.abs(v[:, 7] - 1.0)))
        if err > max_trace_err:
            max_trace_err = err
        if n % eig_every == 0 or n == T - 1:
            ev = float(np.linalg.eigvalsh(rho).min())
            if ev < min_eig:
                min_eig = ev
        if n >= burn:
            m = L > n
            if not m.any():
                break
            vm = v[m]
            tot[m, :6] += vm[:, :6]
            tot[m, 6] += vm[:, 6] - vm[:, 0] * vm[:, 2]
            cnt[m] += 1
    with np.errstate(divide='ignore', invalid='ignore'):
        out = np.where(cnt[:, None] > 0, tot / np.maximum(cnt, 1)[:, None],
                       np.nan)
    return dict(readings=out, max_trace_err=max_trace_err, min_eig=min_eig,
                n_scored=cnt)


# =============================================================================
# THE TWO-QUBIT CHANNEL SIMULATION  (PROMPT 097's unit, with the coherence)
# =============================================================================

def simulate_channel(x: np.ndarray, lengths: np.ndarray, fs: int, eta: float,
                     f0: float, theta: float, g: float, gamma: float,
                     eig_every: int = 10 ** 9, store=np.float32):
    """PROMPT 097's Method A unit, recording the E-qubit coherence as well.

    The arithmetic is PROMPT 097's simulate() step for step and in the same
    order, with the reduced coherence z = rho_E[0, 1] = rho[0, 2] + rho[1, 3]
    recorded alongside p_E and p_I. A check reported with guard 4 confirms
    that p_E and p_I are identical to u.simulate's. store is PROMPT 097's
    float32 everywhere in the run; guard 4 also runs it at float64, because
    the float32 recording of p_E is itself about 1e-10 of the mean level and
    would otherwise hide what that guard is testing.
    """
    B, T = x.shape
    Mt = np.ascontiguousarray(
        u.fixed_superop(theta, g, gamma).T).astype(np.complex128)
    rho = np.zeros((B, 4, 4), np.complex128)
    rho[:, 0, 0] = 1.0
    phi = 2.0 * np.pi * float(f0) * np.arange(T) / float(fs)
    e_minus = np.exp(-1j * phi)
    e_plus = np.exp(1j * phi)
    R = np.empty((B, 2, 2), np.complex128)
    pE = np.empty((B, T), store)
    pI = np.empty((B, T), store)
    z = np.empty((B, T), np.complex128)
    half_eta = 0.5 * float(eta)
    max_trace_err = 0.0
    min_eig = 1.0
    for n in range(T):
        ang = half_eta * x[:, n].astype(np.float64)
        u.pump_rotation(ang, e_minus[n], e_plus[n], R)
        U = u.kron_batch(R, R)
        rho = U @ rho @ np.conj(np.swapaxes(U, 1, 2))
        rho = (rho.reshape(B, 16) @ Mt).reshape(B, 4, 4)
        d = rho.reshape(B, 16)[:, ::5].real
        pE[:, n] = d[:, 2] + d[:, 3]
        pI[:, n] = d[:, 1] + d[:, 3]
        z[:, n] = rho[:, 0, 2] + rho[:, 1, 3]
        err = float(np.max(np.abs(d.sum(1) - 1.0)))
        if err > max_trace_err:
            max_trace_err = err
        if n % eig_every == 0 or n == T - 1:
            ev = float(np.linalg.eigvalsh(rho).min())
            if ev < min_eig:
                min_eig = ev
    return dict(pE=pE, pI=pI, z=z, max_trace_err=max_trace_err,
                min_eig=min_eig)


def time_mask(lengths: np.ndarray, T: int, burn: int):
    """(n_win, T) weight of 1 for burn <= t < length, and the counts."""
    L = np.asarray(lengths, int)
    tt = np.arange(T)[None, :]
    m = ((tt >= burn) & (tt < L[:, None])).astype(np.float64)
    return m, m.sum(1)


def cross_means(za: np.ndarray, zb: np.ndarray, mask: np.ndarray,
                cnt: np.ndarray):
    """Means over the scored samples of Re(za conj(zb)) and Im(za conj(zb))
    for a batch of (B, T) complex series."""
    with np.errstate(divide='ignore', invalid='ignore'):
        re = ((za.real * zb.real + za.imag * zb.imag)
              * mask).sum(1) / cnt
        im = ((za.imag * zb.real - za.real * zb.imag)
              * mask).sum(1) / cnt
    return re, im


def product_pair_readings(za: np.ndarray, zb: np.ndarray, mask: np.ndarray,
                          cnt: np.ndarray):
    """The in-step and lead readings of a product state from the two E-qubit
    coherences.

    For rho = rho1 kron rho2 the quantum readings reduce to
    1/2 <X1 X2 + Y1 Y2> = 2 Re(z1 conj(z2)) and
    1/2 <X1 Y2 - Y1 X2> = 2 Im(z1 conj(z2)), with z = rho_E[0, 1].
    """
    re, im = cross_means(za, zb, mask, cnt)
    return 2.0 * re, 2.0 * im


def c1_from_channels(pEm: np.ndarray, pIm: np.ndarray, z: np.ndarray,
                     mask: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """The seven C1 readings for all 28 pairs from the channel simulations.

    pEm, pIm   (n_win, 8) the per-channel mean levels after burn-in
    z          (n_win, 8, T) the E-qubit coherence

    The joint reading of a product state is identically zero at every sample,
    so it is zero here; guard 4 checks that against the four-qubit run.
    """
    n_win, _, T = z.shape
    za = np.ascontiguousarray(z[:, PAIR_A, :].reshape(n_win * N_PAIRS, T))
    zb = np.ascontiguousarray(z[:, PAIR_B, :].reshape(n_win * N_PAIRS, T))
    mk = np.repeat(mask, N_PAIRS, axis=0)
    ct = np.repeat(cnt, N_PAIRS)
    in_step, lead = product_pair_readings(za, zb, mk, ct)
    out = np.empty((n_win, N_PAIRS, 7), np.float64)
    out[:, :, 0] = pEm[:, PAIR_A]
    out[:, :, 1] = pIm[:, PAIR_A]
    out[:, :, 2] = pEm[:, PAIR_B]
    out[:, :, 3] = pIm[:, PAIR_B]
    out[:, :, 4] = in_step.reshape(n_win, N_PAIRS)
    out[:, :, 5] = lead.reshape(n_win, N_PAIRS)
    out[:, :, 6] = 0.0
    return out


# =============================================================================
# THE CLASSICAL TWIN  (PROMPT 098's recursion, kept as a complex series)
# =============================================================================

def band_series(x: np.ndarray, lengths: np.ndarray, fs: int, f0: float,
                gamma: float) -> np.ndarray:
    """PROMPT 098's recursion, returning the complex series a_n.

    a_n = sqrt(1 - gamma) (a_{n-1} + x_n exp(-i phi_n)), a_{-1} = 0, the leak
    applied after the input is added - the same statement as PROMPT 098's
    rung0_values, which returns the mean of |a_n|^2 and is what the band power
    itself is taken from. The cross readings and the band covariance need the
    series; a check reported with guard 5 confirms that the mean of |a_n|^2
    over this series equals rung0_values to machine precision.
    """
    B, T = x.shape
    dec = np.sqrt(1.0 - float(gamma))
    phase = np.exp(-2j * np.pi * float(f0) * np.arange(T) / float(fs))
    out = np.empty((B, T), np.complex128)
    a = np.zeros(B, np.complex128)
    for n in range(T):
        a = dec * (a + x[:, n].astype(np.float64) * phase[n])
        out[:, n] = a
    return out


def twin_cross_all(a: np.ndarray, mask: np.ndarray, cnt: np.ndarray):
    """Means of Re(a1 conj(a2)) and Im(a1 conj(a2)) for all 28 pairs."""
    n_win, _, T = a.shape
    aa = np.ascontiguousarray(a[:, PAIR_A, :].reshape(n_win * N_PAIRS, T))
    ab = np.ascontiguousarray(a[:, PAIR_B, :].reshape(n_win * N_PAIRS, T))
    mk = np.repeat(mask, N_PAIRS, axis=0)
    ct = np.repeat(cnt, N_PAIRS)
    re, im = cross_means(aa, ab, mk, ct)
    return re.reshape(n_win, N_PAIRS), im.reshape(n_win, N_PAIRS)


def band_cov(a: np.ndarray, lengths: np.ndarray, burn: int) -> np.ndarray:
    """The 8x8 Hermitian mean_n(a_j conj(a_k)) as a 16x16 real symmetric
    matrix, [[Re, -Im], [Im, Re]], one per window."""
    n_win = a.shape[0]
    out = np.empty((n_win, 16, 16), np.float64)
    for i in range(n_win):
        L = int(lengths[i])
        A = a[i, :, burn:L]
        H = (A @ A.conj().T) / float(A.shape[1])
        H = 0.5 * (H + H.conj().T)
        out[i] = np.block([[H.real, -H.imag], [H.imag, H.real]])
    return out


MT = {c: np.ascontiguousarray(
    fixed_superop4(PRIMARY_CELL[0], PRIMARY_CELL[1], GAMMA,
                   *COND_WIRES[c]).T).astype(np.complex128)
    for c in CONDITIONS}
MT_FREE = np.ascontiguousarray(
    fixed_superop4(0.0, 0.0, GAMMA, False, False).T).astype(np.complex128)


# =============================================================================
# GUARD 2 - the new operations are valid
# =============================================================================

def guard_new_operations(n_dm: int = G2_N_DM) -> dict:
    """Steps 4 and 5 on random four-qubit density matrices."""
    rng = np.random.default_rng(crc_seed('prompt099', 'guard2'))
    steps = ['share', 'restrain_I1_E2', 'restrain_I2_E1']
    worst = {s: dict(trace_err=0.0, min_eig=1.0) for s in steps}
    for _ in range(n_dm):
        G = rng.standard_normal((16, 16)) + 1j * rng.standard_normal((16, 16))
        rho = G @ G.conj().T
        rho = rho / np.trace(rho).real
        jj = rng.uniform(-1.0, 1.0)
        gg = rng.uniform(0.0, 1.0)
        kr = dict(share=[u_share(jj)],
                  restrain_I1_E2=kraus_cross(gg, Q_I1, Q_E2),
                  restrain_I2_E1=kraus_cross(gg, Q_I2, Q_E1))
        for name in steps:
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
# GUARD 6 - the architect's reference values on a fixed artificial input
# =============================================================================

def g6_input():
    rng = np.random.default_rng(1)
    c = rng.normal(size=G6_N)
    x1 = 0.7 * c + 0.71 * rng.normal(size=G6_N)
    x2 = 0.7 * np.roll(c, 4) + 0.71 * rng.normal(size=G6_N)
    return x1 / x1.std(), x2 / x2.std()


def guard_reference_values() -> dict:
    """Reproduce the architect's numbers before any EEG is touched."""
    x1, x2 = g6_input()
    lengths = np.array([G6_N], int)
    X1 = x1[None, :].astype(np.float32)
    X2 = x2[None, :].astype(np.float32)
    th, g = PRIMARY_CELL
    mask, cnt = time_mask(lengths, G6_N, G6_BURN)
    per_cond, worst = {}, 0.0
    for cond in CONDITIONS:
        r = simulate_pair4(X1, X2, lengths, G6_FS, G6_ETA, G6_F0, MT[cond],
                           G6_BURN, eig_every=G6_N)
        got = dict(zip(READINGS, r['readings'][0].tolist()))
        ref = G6_REF[cond]
        dev = {k: float(got[k] - ref[k]) for k in G6_KEYS}
        wc = max(abs(v) for v in dev.values())
        worst = max(worst, wc)
        per_cond[cond] = dict(
            got={k: float(got[k]) for k in READINGS},
            ref=ref, dev=dev, worst_abs_dev=wc,
            sign_ok=bool(np.sign(got['lead']) == np.sign(ref['lead'])),
            max_trace_err=r['max_trace_err'], min_eig=r['min_eig'])
    # the product shortcut on the same input, for C1
    rc = simulate_channel(np.vstack([X1, X2]), np.array([G6_N, G6_N], int),
                          G6_FS, G6_ETA, G6_F0, th, g, GAMMA)
    st = u.series_stats(rc['pE'], rc['pI'],
                        np.array([G6_N, G6_N], int), G6_FS, G6_BURN)
    ist, ld = product_pair_readings(rc['z'][:1], rc['z'][1:], mask, cnt)
    short = dict(pE1=float(st['mean_pE'][0]), pI1=float(st['mean_pI'][0]),
                 pE2=float(st['mean_pE'][1]), pI2=float(st['mean_pI'][1]),
                 in_step=float(ist[0]), lead=float(ld[0]), joint=0.0)
    c1 = per_cond['C1']['got']
    shortcut_dev = {k: float(short[k] - c1[k]) for k in READINGS}
    return dict(f0=G6_F0, eta=G6_ETA, burn=G6_BURN, n_samples=G6_N,
                tol=G6_TOL, per_condition=per_cond,
                worst_abs_dev=worst,
                shortcut_c1=short,
                shortcut_max_abs_dev=max(abs(v) for v in
                                         shortcut_dev.values()),
                shortcut_dev=shortcut_dev,
                signs_ok=bool(all(v['sign_ok'] for v in per_cond.values())),
                ok=bool(worst <= G6_TOL
                        and all(v['sign_ok'] for v in per_cond.values())))


# =============================================================================
# GUARD 4 - C1 is a product
# =============================================================================

def guard_product(subject: str, eta: float, f0: float = 10.0) -> dict:
    """The four-qubit run with both wires off against the product shortcut,
    on 20 windows and 3 pairs.

    The comparison is made with the channel simulation recording at float64.
    PROMPT 097 records p_E and p_I at float32, and the run keeps that so that
    guard 3 can reproduce PROMPT 097's patient means exactly; the float32
    rounding of p_E is itself about 3e-10 of the mean level, i.e. larger than
    this guard's 1e-10 bar and nothing to do with the product structure, so
    the float32 difference is reported beside the float64 one. The in-step,
    lead and joint readings are unaffected: the coherence is complex128 in
    both paths.

    Also checks that the channel simulation's p_E and p_I are identical to
    PROMPT 097's simulate().
    """
    meta = u.load_meta(subject)
    n = int(min(G4_N_WINDOWS, len(meta['length'])))
    X = np.asarray(u.load_x(subject, mmap=True)[:n])
    fs = int(meta['fs'][0])
    burn = int(round(BURN_IN_SEC * fs))
    lengths = np.asarray(meta['length'][:n], int)
    T = X.shape[2]
    th, g = PRIMARY_CELL
    mask, cnt = time_mask(lengths, T, burn)

    xch, lch = u.flatten_rows(X, lengths)
    r32 = simulate_channel(xch, lch, fs, eta, f0, th, g, GAMMA)
    ru = u.simulate(xch, lch, fs, eta, f0, th, g, GAMMA, 'A',
                    eig_every=10 ** 9)
    ident = dict(
        pE=float(np.max(np.abs(r32['pE'].astype(np.float64)
                               - ru['pE'].astype(np.float64)))),
        pI=float(np.max(np.abs(r32['pI'].astype(np.float64)
                               - ru['pI'].astype(np.float64)))))
    short = {}
    for tag, rc in (('float64',
                     simulate_channel(xch, lch, fs, eta, f0, th, g, GAMMA,
                                      store=np.float64)),
                    ('float32', r32)):
        st = u.series_stats(rc['pE'], rc['pI'], lch, fs, burn)
        short[tag] = (st['mean_pE'].reshape(n, N_CH),
                      st['mean_pI'].reshape(n, N_CH),
                      rc['z'].reshape(n, N_CH, T))

    per_pair, worst, worst32, worst_joint = {}, 0.0, 0.0, 0.0
    trace_err, min_eig = 0.0, 1.0
    for (ca, cb) in G4_PAIRS:
        x1 = np.ascontiguousarray(X[:, ca, :])
        x2 = np.ascontiguousarray(X[:, cb, :])
        r4 = simulate_pair4(x1, x2, lengths, fs, eta, f0, MT['C1'], burn,
                            eig_every=EIG_EVERY)
        trace_err = max(trace_err, r4['max_trace_err'])
        min_eig = min(min_eig, r4['min_eig'])
        per = {}
        for tag in ('float64', 'float32'):
            pEm, pIm, z = short[tag]
            ist, ld = product_pair_readings(z[:, ca, :], z[:, cb, :],
                                            mask, cnt)
            sh = np.column_stack([pEm[:, ca], pIm[:, ca], pEm[:, cb],
                                  pIm[:, cb], ist, ld, np.zeros(n)])
            d = np.abs(r4['readings'] - sh)
            per[tag] = {k: float(d[:, j].max())
                        for j, k in enumerate(READINGS)}
        worst = max(worst, max(per['float64'].values()))
        worst32 = max(worst32, max(per['float32'].values()))
        wj = float(np.abs(r4['readings'][:, 6]).max())
        worst_joint = max(worst_joint, wj)
        per_pair[f'{ca + 1}-{cb + 1}'] = dict(
            max_abs_diff=per['float64'], max_abs_diff_float32=per['float32'],
            max_abs_joint=wj, max_trace_err=r4['max_trace_err'],
            min_eig=r4['min_eig'])
    return dict(subject=subject, n_windows=n,
                pairs=[f'{a + 1}-{b + 1}' for a, b in G4_PAIRS],
                f0=float(f0), eta=float(eta), tol=G4_TOL,
                per_pair=per_pair, worst_abs_diff=worst,
                worst_abs_diff_float32=worst32,
                worst_abs_joint=worst_joint,
                max_trace_err=trace_err, min_eig=min_eig,
                channel_sim_identical_to_097=ident,
                ok=bool(worst < G4_TOL and worst_joint < G4_TOL
                        and max(ident.values()) == 0.0))


# =============================================================================
# GUARD 5 - the twin is the small-pump limit
# =============================================================================

def guard_small_pump(subject: str) -> dict:
    """C1 in-step and lead at eta = 1e-3 with the couplings off against the
    twin's Re and Im readings, on 50 windows and one pair.

    The quantum readings carry the 1/2 (XX + YY) normalisation, which puts a
    factor of exactly 2 between the two sides; the ratio is reported as it
    comes and the 1 % test is applied after it is removed.
    """
    meta = u.load_meta(subject)
    n = int(min(G5_N_WINDOWS, len(meta['length'])))
    X = np.asarray(u.load_x(subject, mmap=True)[:n])
    fs = int(meta['fs'][0])
    burn = int(round(BURN_IN_SEC * fs))
    lengths = np.asarray(meta['length'][:n], int)
    T = X.shape[2]
    ca, cb = G5_PAIR
    mask, cnt = time_mask(lengths, T, burn)
    scale = (G5_ETA / 2.0) ** 2
    per_f0 = {}
    worst_rel = 0.0
    n_failed = 0
    worst_ratio_dev = 0.0
    bp_check = 0.0
    for f0 in F0_LIST:
        xch, lch = u.flatten_rows(X, lengths)
        a = band_series(xch, lch, fs, f0, GAMMA).reshape(n, N_CH, T)
        bp_series = ((np.abs(a) ** 2) * mask[:, None, :]).sum(2) / cnt[:, None]
        bp_ref = t98.rung0_values(xch, lch, fs, f0, GAMMA,
                                  burn).reshape(n, N_CH)
        bp_check = max(bp_check, float(np.max(
            np.abs(bp_series - bp_ref) / np.maximum(np.abs(bp_ref), 1e-300))))
        tre, tim = cross_means(a[:, ca, :], a[:, cb, :], mask, cnt)
        rc = simulate_channel(np.ascontiguousarray(
            X[:, [ca, cb], :].reshape(n * 2, T)),
            np.repeat(lengths, 2), fs, G5_ETA, f0, 0.0, 0.0, GAMMA)
        zz = rc['z'].reshape(n, 2, T)
        ist, ld = product_pair_readings(zz[:, 0, :], zz[:, 1, :], mask, cnt)
        bpg = np.sqrt(np.abs(bp_ref[:, ca] * bp_ref[:, cb]))
        out = {}
        for name, got, ref in (('in_step', ist, tre), ('lead', ld, tim)):
            lhs_spec = got / scale
            lhs = lhs_spec / 2.0
            diff = np.abs(lhs - ref)
            rel = diff / np.maximum(np.abs(ref), 1e-300)
            ok_rel = rel <= G5_REL_TOL
            ok_abs = diff <= G5_ABS_FRAC * bpg
            passed = ok_rel | ok_abs
            wr = float(rel.max())
            ratio = lhs_spec / np.where(np.abs(ref) > 0, ref, np.nan)
            out[name] = dict(
                mean_lhs_over_2=float(lhs.mean()), mean_twin=float(ref.mean()),
                worst_rel_after_factor2=wr,
                worst_abs_over_band_power=float((diff / bpg).max()),
                n_pass_rel=int(ok_rel.sum()),
                n_pass_abs_only=int((ok_abs & ~ok_rel).sum()),
                n_failed=int((~passed).sum()), n_series=int(len(ref)),
                mean_ratio_to_spec=float(np.nanmean(ratio)),
                max_abs_ratio_dev_from_2=float(
                    np.nanmax(np.abs(ratio - 2.0))))
            worst_rel = max(worst_rel, wr)
            n_failed += int((~passed).sum())
            worst_ratio_dev = max(worst_ratio_dev,
                                  out[name]['max_abs_ratio_dev_from_2'])
        per_f0[f0] = out
    return dict(subject=subject, n_windows=n, pair=f'{ca + 1}-{cb + 1}',
                eta=G5_ETA, rel_tol=G5_REL_TOL, abs_frac=G5_ABS_FRAC,
                per_f0=per_f0, worst_rel_after_factor2=worst_rel,
                n_failed=int(n_failed),
                worst_ratio_dev_from_2=worst_ratio_dev,
                band_power_series_vs_rung0_max_rel=bp_check,
                ok=bool(n_failed == 0))


# =============================================================================
# THE RUN  (one worker call = one block of windows of one patient)
# =============================================================================

def pair_job(args):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _pair_job(args)


def _pair_job(args):
    """Every (window, pair, frequency, condition) of one block of windows.

    C1 comes from the product shortcut (8 two-qubit channel simulations);
    C2, C3 and C4 come from the four-qubit simulation, batched over
    (window, pair). The twin is run on the same block.
    """
    subject, tag, idx, etas, f0_list, shard = args
    t0 = time.time()
    idx = np.asarray(idx, int)
    meta = u.load_meta(subject)
    X = np.asarray(u.load_x(subject, mmap=True)[idx])
    nw = X.shape[0]
    T = X.shape[2]
    fs = int(meta['fs'][0])
    burn = int(round(BURN_IN_SEC * fs))
    lengths = np.asarray(meta['length'], int)[idx]
    mask, cnt = time_mask(lengths, T, burn)
    nf = len(f0_list)
    th, g = PRIMARY_CELL

    xch, lch = u.flatten_rows(X, lengths)
    x1 = np.ascontiguousarray(X[:, PAIR_A, :].reshape(nw * N_PAIRS, T))
    x2 = np.ascontiguousarray(X[:, PAIR_B, :].reshape(nw * N_PAIRS, T))
    lpair = np.repeat(lengths, N_PAIRS)

    pair = np.full((nw, N_PAIRS, nf, len(CONDITIONS), 7), np.nan, np.float32)
    bp = np.full((nw, N_CH, nf), np.nan, np.float64)
    cr = np.full((nw, N_PAIRS, nf, 2), np.nan, np.float64)
    cv = np.full((nw, nf, 16, 16), np.nan, np.float64)
    worst_trace, min_eig = 0.0, 1.0

    for fi, f0 in enumerate(f0_list):
        eta = float(etas[f0])
        # ---- the classical twin ------------------------------------------
        a = band_series(xch, lch, fs, f0, GAMMA).reshape(nw, N_CH, T)
        bp[:, :, fi] = t98.rung0_values(xch, lch, fs, f0, GAMMA,
                                        burn).reshape(nw, N_CH)
        re, im = twin_cross_all(a, mask, cnt)
        cr[:, :, fi, 0] = re
        cr[:, :, fi, 1] = im
        cv[:, fi] = band_cov(a, lengths, burn)
        del a
        # ---- C1 from the product shortcut --------------------------------
        rc = simulate_channel(xch, lch, fs, eta, f0, th, g, GAMMA)
        worst_trace = max(worst_trace, rc['max_trace_err'])
        st = u.series_stats(rc['pE'], rc['pI'], lch, fs, burn)
        pair[:, :, fi, 0, :] = c1_from_channels(
            st['mean_pE'].reshape(nw, N_CH), st['mean_pI'].reshape(nw, N_CH),
            rc['z'].reshape(nw, N_CH, T), mask, cnt)
        del rc
        # ---- C2, C3, C4 on four qubits -----------------------------------
        for ci, cond in enumerate(QUANTUM_CONDITIONS, start=1):
            Mt = MT[cond]
            for s0 in range(0, nw, PAIR_CHUNK):
                s1 = min(nw, s0 + PAIR_CHUNK)
                rows = slice(s0 * N_PAIRS, s1 * N_PAIRS)
                r4 = simulate_pair4(x1[rows], x2[rows], lpair[rows], fs, eta,
                                    f0, Mt, burn)
                worst_trace = max(worst_trace, r4['max_trace_err'])
                min_eig = min(min_eig, r4['min_eig'])
                pair[s0:s1, :, fi, ci, :] = r4['readings'].reshape(
                    s1 - s0, N_PAIRS, 7)

    n_rows = 0
    if shard:
        SHARD_DIR.mkdir(parents=True, exist_ok=True)
        files = np.asarray(meta['src_file'])[idx]
        starts = meta['start'].astype(float)[idx]
        kinds = meta['kind'].astype(int)[idx]
        with gzip.open(SHARD_DIR / f'pair_{subject}_{tag:05d}.csv.gz', 'wt',
                       newline='') as fh:
            for i in range(nw):
                head = (f'{subject},{files[i]},{starts[i]:g},'
                        f'{KIND_NAME[kinds[i]]},')
                for pi, (ca, cb) in enumerate(PAIRS):
                    mid = f'{ca + 1},{cb + 1},'
                    for fi, f0 in enumerate(f0_list):
                        for ci, cond in enumerate(CONDITIONS):
                            v = pair[i, pi, fi, ci]
                            fh.write(head + mid + f'{f0:g},{cond},'
                                     + ','.join(f'{x:.7g}' for x in v) + '\n')
                            n_rows += 1
        with gzip.open(SHARD_DIR / f'twin_{subject}_{tag:05d}.csv.gz', 'wt',
                       newline='') as fh:
            for i in range(nw):
                head = (f'{subject},{files[i]},{starts[i]:g},'
                        f'{KIND_NAME[kinds[i]]},')
                for pi, (ca, cb) in enumerate(PAIRS):
                    mid = f'{ca + 1},{cb + 1},'
                    for fi, f0 in enumerate(f0_list):
                        fh.write(head + mid + f'{f0:g},'
                                 + f'{bp[i, ca, fi]:.7g},{bp[i, cb, fi]:.7g},'
                                 + f'{cr[i, pi, fi, 0]:.7g},'
                                 + f'{cr[i, pi, fi, 1]:.7g}\n')
    return dict(subject=subject, tag=int(tag), idx=idx, pair=pair,
                bp=bp.astype(np.float32), cr=cr.astype(np.float32), cv=cv,
                n_rows=n_rows, n_windows=int(nw),
                worst_trace_err=worst_trace, min_eig=min_eig,
                seconds=time.time() - t0)


def window_selection_union(subjects):
    """The union over seeds 0-9 and both labellings of the windows
    select_windows keeps - the cost rule's reduced set."""
    keep = {}
    for s in subjects:
        kind = u.load_meta(s)['kind'].astype(int)
        got = set()
        for lab in LABELLINGS:
            for seed in SEEDS:
                idx, _ = p2.select_windows(dict(kind=kind), lab, seed)
                got.update(int(i) for i in idx)
        keep[s] = np.array(sorted(got), int)
    return keep


def make_jobs(subjects, etas, f0_list, keep=None, shard=True,
              block=WIN_BLOCK):
    jobs = []
    for s in subjects:
        n = int(len(u.load_meta(s)['length']))
        idx = np.arange(n) if keep is None else np.asarray(keep[s], int)
        for lo in range(0, len(idx), block):
            jobs.append((s, lo, idx[lo:lo + block], etas, f0_list, shard))
    return jobs


def merge_results(results, subjects):
    """One dict of arrays per patient, windows in cache order.

    kind, start, seizure_id and length are restricted to the windows that were
    run; full_kind is the whole patient's kind array and wmap takes a full
    window index to its row (-1 if the window was not run), so that
    select_windows can still be applied to the full set.
    """
    out = {}
    for s in subjects:
        part = sorted([r for r in results if r['subject'] == s],
                      key=lambda r: r['tag'])
        if not part:
            continue
        meta = u.load_meta(s)
        idx = np.concatenate([p['idx'] for p in part])
        n_full = int(len(meta['length']))
        wmap = np.full(n_full, -1, int)
        wmap[idx] = np.arange(len(idx))
        out[s] = dict(
            pair=np.concatenate([p['pair'] for p in part], axis=0),
            bp=np.concatenate([p['bp'] for p in part], axis=0),
            cr=np.concatenate([p['cr'] for p in part], axis=0),
            cv=np.concatenate([p['cv'] for p in part], axis=0),
            kind=meta['kind'].astype(int)[idx],
            seizure_id=meta['seizure_id'].astype(int)[idx],
            start=meta['start'].astype(float)[idx],
            length=meta['length'].astype(int)[idx],
            full_kind=meta['kind'].astype(int), wmap=wmap, win_index=idx,
            n_full=n_full, fs=int(meta['fs'][0]))
    return out


def concat_shards(prefix, path, header, subjects):
    def order(p):
        _, sub, blk = p.name.split('.')[0].split('_')
        return (subjects.index(sub) if sub in subjects else 99, int(blk))

    names = sorted(SHARD_DIR.glob(f'{prefix}_*.csv.gz'), key=order)
    with gzip.open(path, 'wt', newline='') as out:
        out.write(header)
        for p in names:
            with gzip.open(p, 'rt') as fh:
                while True:
                    buf = fh.read(1 << 22)
                    if not buf:
                        break
                    out.write(buf)
    return path.stat().st_size


# =============================================================================
# GUARD 3 - C1 reproduces PROMPT 097
# =============================================================================

def c1_levels_job(args):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _c1_levels_job(args)


def _c1_levels_job(args):
    """Guard 3's C1 levels for one block of windows, kept at float64.

    The run stores every reading as float32, following PROMPT 097's own
    recording of p_E. That cast moves a per-patient mean by up to about
    2e-09, which is well inside the 5e-09 half-step of PROMPT 097's table
    but enough to tip a mean sitting on a rounding midpoint into the
    neighbouring 8-decimal value. Guard 3 therefore recomputes the C1 levels
    from the same two-qubit channel simulations with the per-window means
    kept at float64. The four-qubit simulation is not involved, because C1
    comes from the product shortcut.

    Returns the per-(frequency, kind, quantity) sum over windows and channels
    and the number of values, so that blocks combine into a patient mean.
    """
    subject, idx, etas, f0_list = args
    idx = np.asarray(idx, int)
    meta = u.load_meta(subject)
    X = np.asarray(u.load_x(subject, mmap=True)[idx])
    nw = X.shape[0]
    fs = int(meta['fs'][0])
    burn = int(round(BURN_IN_SEC * fs))
    lengths = np.asarray(meta['length'], int)[idx]
    kinds = np.asarray(meta['kind'], int)[idx]
    xch, lch = u.flatten_rows(X, lengths)
    th, g = PRIMARY_CELL
    levels = {}
    for f0 in f0_list:
        rc = simulate_channel(xch, lch, fs, float(etas[f0]), f0, th, g,
                              GAMMA, store=np.float64)
        st = u.series_stats(rc['pE'], rc['pI'], lch, fs, burn)
        del rc
        for q in ('mean_pE', 'mean_pI'):
            v = st[q].reshape(nw, N_CH).astype(np.float64)
            for kd in np.unique(kinds):
                m = kinds == kd
                levels[(float(f0), int(kd), q)] = (float(v[m].sum()),
                                                   int(m.sum()) * N_CH)
    return dict(subject=subject, levels=levels)


def guard_reproduce_097(data, f0_list, runner, etas) -> dict:
    """The C1 levels against PROMPT 097's Method A primary-cell per-patient
    means.

    Each channel appears in exactly 7 of the 28 pairs, so the mean of p_E1 and
    p_E2 over all pairs and both slots is the mean over the 8 channels with
    equal weight; the recomputation takes it over the 8 channels directly.
    PROMPT 097's table is stored rounded to 8 decimals, so the comparison is
    made with both sides rounded the same way, as PROMPT 098's guard 2 did,
    and the unrounded difference is reported beside it.

    The deciding numbers come from the float64 recomputation in
    _c1_levels_job. The same comparison on the run's float32 readings is
    reported beside them, with every key whose 8-decimal value differs and
    its distance to the midpoint of that grid, because the first full run
    failed this guard on 19 of the 528 means for that reason alone.
    """
    import pandas as pd
    ref = pd.read_csv(P097_DIR / 'patient_means.csv.gz')
    ref = ref[(ref['method'] == 'A') & (ref['theta'] == PRIMARY_CELL[0])
              & (ref['g'] == PRIMARY_CELL[1])
              & (ref['quantity'].isin(['mean_pE', 'mean_pI']))]
    key = {(r.patient, float(r.f0), r.kind, r.quantity): float(r.mean)
           for r in ref.itertuples()}

    jobs = [(s, data[s]['win_index'][i:i + WIN_BLOCK], etas, f0_list)
            for s in sorted(data)
            for i in range(0, len(data[s]['win_index']), WIN_BLOCK)]
    acc = {}
    for part in runner(c1_levels_job, jobs):
        for k, (tot, n) in part['levels'].items():
            a = acc.setdefault((part['subject'],) + k, [0.0, 0])
            a[0] += tot
            a[1] += n

    worst_round, worst_raw, n_cmp, n_missing = 0.0, 0.0, 0, 0
    worst_round32, worst_raw32, worst_cast = 0.0, 0.0, 0.0
    per_patient, flips = {}, []
    grid = 10.0 ** (-G3_REF_DECIMALS)
    for s, d in sorted(data.items()):
        P = d['pair']
        wp = 0.0
        for fi, f0 in enumerate(f0_list):
            for kd, kname in KIND_NAME.items():
                m = d['kind'] == kd
                if not m.any():
                    continue
                for q, (ja, jb) in (('mean_pE', (0, 2)),
                                    ('mean_pI', (1, 3))):
                    k = (s, float(f0), kname, q)
                    a = acc.get((s, float(f0), int(kd), q))
                    if k not in key or a is None:
                        n_missing += 1
                        continue
                    got = a[0] / a[1]
                    got32 = float(np.mean(np.concatenate([
                        P[m, :, fi, 0, ja].ravel(),
                        P[m, :, fi, 0, jb].ravel()]).astype(np.float64)))
                    r = key[k]
                    rnd = abs(round(got, G3_REF_DECIMALS)
                              - round(r, G3_REF_DECIMALS))
                    rnd32 = abs(round(got32, G3_REF_DECIMALS)
                                - round(r, G3_REF_DECIMALS))
                    worst_raw = max(worst_raw, abs(got - r))
                    worst_round = max(worst_round, rnd)
                    worst_raw32 = max(worst_raw32, abs(got32 - r))
                    worst_round32 = max(worst_round32, rnd32)
                    worst_cast = max(worst_cast, abs(got - got32))
                    wp = max(wp, rnd)
                    n_cmp += 1
                    if rnd32 > G3_TOL:
                        flips.append(dict(
                            patient=s, f0=float(f0), kind=kname, quantity=q,
                            n_windows=int(m.sum()), reference=r,
                            float32=got32, float64=got,
                            abs_diff_float32=abs(got32 - r),
                            abs_diff_float64=abs(got - r),
                            dist_to_grid_midpoint=abs(
                                (got32 / grid) % 1 - 0.5) * grid,
                            rounded_float64_ok=bool(rnd <= G3_TOL)))
        per_patient[s] = wp
    return dict(n_compared=n_cmp, n_missing=n_missing, tol=G3_TOL,
                decimals=G3_REF_DECIMALS,
                per_window_means='float64 (recomputed channel simulations)',
                max_abs_diff_rounded=worst_round,
                max_abs_diff_unrounded=worst_raw,
                max_abs_diff_rounded_float32=worst_round32,
                max_abs_diff_unrounded_float32=worst_raw32,
                max_abs_float64_minus_float32=worst_cast,
                n_float32_rounding_flips=len(flips),
                float32_rounding_flips=flips,
                per_patient=per_patient,
                ok=bool(n_missing == 0 and worst_round < G3_TOL))


# =============================================================================
# PER-PATIENT AGGREGATES
# =============================================================================

def patient_tables(data, f0_list):
    """pair_patient_means and twin_patient_means: per patient, kind, pair and
    frequency, the mean and the standard deviation over that patient's windows
    of each reading."""
    import pandas as pd
    rows, trows = [], []
    for s, d in sorted(data.items()):
        P = d['pair']
        for kd, kname in KIND_NAME.items():
            m = d['kind'] == kd
            n = int(m.sum())
            if n == 0:
                continue
            mu = np.nanmean(P[m].astype(np.float64), axis=0)
            sd = (np.nanstd(P[m].astype(np.float64), axis=0, ddof=1)
                  if n > 1 else np.full(mu.shape, np.nan))
            bp = d['bp'][m].astype(np.float64)
            cr = d['cr'][m].astype(np.float64)
            tmu = np.nanmean(cr, axis=0)
            tsd = (np.nanstd(cr, axis=0, ddof=1) if n > 1
                   else np.full(tmu.shape, np.nan))
            bmu = np.nanmean(bp, axis=0)
            bsd = (np.nanstd(bp, axis=0, ddof=1) if n > 1
                   else np.full(bmu.shape, np.nan))
            for pi, (ca, cb) in enumerate(PAIRS):
                for fi, f0 in enumerate(f0_list):
                    base = dict(patient=s, kind=kname, ch_a=ca + 1,
                                ch_b=cb + 1, f0=float(f0), n_windows=n)
                    for ci, cond in enumerate(CONDITIONS):
                        r = dict(base, condition=cond)
                        for j, nm in enumerate(READINGS):
                            r[nm] = float(mu[pi, fi, ci, j])
                            r[nm + '_sd'] = float(sd[pi, fi, ci, j])
                        rows.append(r)
                    trows.append(dict(
                        base, bp1=float(bmu[ca, fi]), bp2=float(bmu[cb, fi]),
                        cross_re=float(tmu[pi, fi, 0]),
                        cross_im=float(tmu[pi, fi, 1]),
                        bp1_sd=float(bsd[ca, fi]), bp2_sd=float(bsd[cb, fi]),
                        cross_re_sd=float(tsd[pi, fi, 0]),
                        cross_im_sd=float(tsd[pi, fi, 1])))
    return pd.DataFrame(rows), pd.DataFrame(trows)


# =============================================================================
# ANALYSIS A - class contrast of each reading, and C - which pairs
# =============================================================================

def per_pair_contrast(data, f0_list):
    """Per patient and pair, (ictal mean - interictal mean) / interictal SD,
    for every reading, condition and frequency: (n_pairs, nf, n_cond, 7)."""
    out = {}
    for s, d in sorted(data.items()):
        P = d['pair'].astype(np.float64)
        mi = d['kind'] == p2.KIND_INTER
        mc = d['kind'] == p2.KIND_ICTAL
        if not mi.any() or not mc.any():
            continue
        m_int = np.nanmean(P[mi], axis=0)
        s_int = np.nanstd(P[mi], axis=0, ddof=1)
        m_ict = np.nanmean(P[mc], axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            out[s] = np.where(s_int > 0, (m_ict - m_int) / s_int, np.nan)
    return out


def one_sample_row(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return dict(mean_effect=float(np.nan), ci_lo=np.nan, ci_hi=np.nan,
                    wilcoxon_p=np.nan, rank_biserial=np.nan,
                    n_same_sign=0, n_patients=int(len(v)),
                    sd_over_patients=np.nan)
    lo, hi = p2.boot_mean_ci(v)
    pw, _ = p2.wilcoxon_pratt(v, np.zeros(len(v)))
    m = float(v.mean())
    return dict(mean_effect=m, ci_lo=lo, ci_hi=hi, wilcoxon_p=pw,
                rank_biserial=float(p2.pratt_rank_biserial(
                    v, np.zeros(len(v)))),
                n_same_sign=int((np.sign(v) == np.sign(m)).sum()),
                n_patients=int(len(v)),
                sd_over_patients=float(v.std(ddof=1)))


def contrast_table(cmap, f0_list):
    """Analysis A: the per-pair contrast averaged over the 28 pairs, then over
    patients."""
    import pandas as pd
    subs = sorted(cmap)
    stack = np.stack([np.nanmean(cmap[s], axis=0) for s in subs])
    rows = []
    for j, nm in enumerate(READINGS):
        for ci, cond in enumerate(CONDITIONS):
            for fi, f0 in enumerate(f0_list):
                r = dict(reading=nm, condition=cond, f0=float(f0))
                r.update(one_sample_row(stack[:, fi, ci, j]))
                rows.append(r)
    return pd.DataFrame(rows)


def pair_map_table(cmap, f0_list):
    """Analysis C: the 8x8 map of the mean contrast per pair, and its SD over
    patients."""
    import pandas as pd
    subs = sorted(cmap)
    stack = np.stack([cmap[s] for s in subs])      # (n_sub, 28, nf, 4, 7)
    rows = []
    for j, nm in enumerate(READINGS):
        for ci, cond in enumerate(CONDITIONS):
            for fi, f0 in enumerate(f0_list):
                for pi, (ca, cb) in enumerate(PAIRS):
                    v = stack[:, pi, fi, ci, j]
                    v = v[np.isfinite(v)]
                    rows.append(dict(
                        reading=nm, f0=float(f0), condition=cond,
                        ch_a=ca + 1, ch_b=cb + 1,
                        mean_contrast=float(v.mean()) if len(v) else np.nan,
                        sd_over_patients=(float(v.std(ddof=1))
                                          if len(v) > 1 else np.nan),
                        n_patients=int(len(v))))
    return pd.DataFrame(rows)


# =============================================================================
# ANALYSIS B - what each wire changes
# =============================================================================

def wire_effect_table(data, f0_list):
    """Per patient the mean over windows of one kind and over the 28 pairs,
    then the four wire contrasts paired over patients."""
    import pandas as pd
    subs = sorted(data)
    vals = {}
    for s in subs:
        d = data[s]
        P = d['pair'].astype(np.float64)
        for kd, kname in KIND_NAME.items():
            m = d['kind'] == kd
            if not m.any():
                continue
            vals[(s, kname)] = np.nanmean(P[m], axis=(0, 1))   # (nf, 4, 7)
    rows = []
    for kname in ('interictal', 'ictal', 'preictal'):
        have = [s for s in subs if (s, kname) in vals]
        if not have:
            continue
        V = np.stack([vals[(s, kname)] for s in have])
        for j, nm in enumerate(READINGS):
            for fi, f0 in enumerate(f0_list):
                r = dict(reading=nm, f0=float(f0), kind=kname,
                         n_patients=len(have))
                for name, *terms in WIRE_EFFECTS:
                    v = np.zeros(len(have))
                    for cond, w in terms:
                        v = v + w * V[:, fi, CONDITIONS.index(cond), j]
                    st = one_sample_row(v)
                    r[name] = st['mean_effect']
                    r[name + '_ci_lo'] = st['ci_lo']
                    r[name + '_ci_hi'] = st['ci_hi']
                    r[name + '_p'] = st['wilcoxon_p']
                    r[name + '_rb'] = st['rank_biserial']
                    r[name + '_n_same_sign'] = st['n_same_sign']
                rows.append(r)
    return pd.DataFrame(rows)


# =============================================================================
# ANALYSIS D - through a seizure
# =============================================================================

def onset_table(data, f0_list):
    """Per seizure, the preictal then the ictal tiles in time order: the mean
    over the 28 pairs of each reading under C4, aligned to onset.

    Onset is the start of the first ictal window of that seizure, so the
    preictal tiles sit at -60, -40 and -20 s and the first ictal tile at 0.
    """
    import pandas as pd
    ci = CONDITIONS.index('C4')
    rows = []
    for s, d in sorted(data.items()):
        sid = d['seizure_id']
        for sz in sorted(set(int(v) for v in sid[sid > 0])):
            m = sid == sz
            ict = m & (d['kind'] == p2.KIND_ICTAL)
            if not ict.any():
                continue
            onset = float(d['start'][ict].min())
            idx = np.where(m)[0]
            idx = idx[np.argsort(d['start'][idx])]
            for i in idx:
                v = np.nanmean(d['pair'][i, :, :, ci, :].astype(np.float64),
                               axis=0)                      # (nf, 7)
                for fi, f0 in enumerate(f0_list):
                    for j, nm in enumerate(READINGS):
                        rows.append(dict(
                            patient=s, seizure_id=int(sz),
                            kind=KIND_NAME[int(d['kind'][i])],
                            offset_s=float(d['start'][i]) - onset,
                            f0=float(f0), reading=nm,
                            value=float(v[fi, j])))
    return pd.DataFrame(rows)


# =============================================================================
# ANALYSIS E - as classifier features
# =============================================================================

def build_features(data, f0_list):
    """The feature blocks per patient. T0-TS is handled per fold, so only its
    band covariances are stored."""
    feat = {}
    for s, d in sorted(data.items()):
        n = d['pair'].shape[0]
        P = d['pair'].astype(np.float64)
        bp = np.log(np.maximum(d['bp'].astype(np.float64), LOG_FLOOR))
        f = {'T0': np.column_stack([bp.reshape(n, -1),
                                    d['cr'].astype(np.float64).reshape(n, -1)]
                                   ).astype(np.float32)}
        for ci, cond in enumerate(CONDITIONS):
            B = P[:, :, :, ci, :].copy()
            B[:, :, :, :4] = np.log(np.maximum(B[:, :, :, :4], LOG_FLOOR))
            f[cond] = B.reshape(n, -1).astype(np.float32)
        f['covs'] = d['cv']
        f['kind'] = d['full_kind']
        f['wmap'] = d['wmap']
        feat[s] = f
    return feat


def reduce_fold(Xtr, Xte, dim):
    """StandardScaler then PCA to dim, both fitted on the training fold."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    A = sc.fit_transform(np.asarray(Xtr, np.float64))
    B = sc.transform(np.asarray(Xte, np.float64))
    k = int(min(dim, A.shape[0] - 1, A.shape[1]))
    pca = PCA(n_components=k, svd_solver='full')
    return pca.fit_transform(A), pca.transform(B), k


def score_cell(args):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _score_cell(args)


def _score_cell(args):
    """One (labelling, seed): every feature set and dimension, leave one
    patient out."""
    feat_path, lab, seed, f0_list = args
    with open(feat_path, 'rb') as fh:
        feat = pickle.load(fh)
    subjects = sorted(feat)
    sel = {}
    for s in subjects:
        idx, y = p2.select_windows(dict(kind=feat[s]['kind']), lab, seed)
        rows = feat[s]['wmap'][idx]
        if (rows < 0).any():                 # cost rule's reduced set
            keep = rows >= 0
            rows, y = rows[keep], y[keep]
        sel[s] = (rows, y)
    usable = [s for s in subjects if len(np.unique(sel[s][1])) >= 2]
    rows = []
    for fset in FEATURE_SETS:
        for test in usable:
            tr = [s for s in usable if s != test]
            ite, yte = sel[test]
            ytr = np.concatenate([sel[s][1] for s in tr])
            if fset == 'T0-TS':
                blocks_tr, blocks_te = [], []
                for fi in range(len(f0_list)):
                    ctr = np.concatenate([feat[s]['covs'][sel[s][0], fi]
                                          for s in tr])
                    cte = feat[test]['covs'][ite, fi]
                    a, b = p2.tangent_features(ctr, cte)
                    blocks_tr.append(a)
                    blocks_te.append(b)
                Xtr = np.column_stack(blocks_tr)
                Xte = np.column_stack(blocks_te)
            else:
                Xtr = np.vstack([feat[s][fset][sel[s][0]] for s in tr])
                Xte = feat[test][fset][ite]
            for dim in DIMS:
                if dim == 'full':
                    A, B, k = Xtr, Xte, int(Xtr.shape[1])
                else:
                    A, B, k = reduce_fold(Xtr, Xte, int(dim))
                sco = p2.run_fold_lda(A, ytr, B)
                a = p2.auc_safe(yte, sco)
                if a is None:
                    continue
                rows.append(dict(patient=test, labelling=lab, set=fset,
                                 dim=dim, n_features=k, seed=seed,
                                 auc=round(float(a), 6),
                                 auc_oracle=round(float(p2.cal(a)), 6)))
    return rows


def feature_overall(auc):
    """Per seed the mean over patients, then the mean and SD over seeds."""
    import pandas as pd
    rows = []
    for lab in LABELLINGS:
        for fset in FEATURE_SETS:
            for dim in DIMS:
                s = auc[(auc['labelling'] == lab) & (auc['set'] == fset)
                        & (auc['dim'] == dim)]
                if not len(s):
                    continue
                per = s.groupby('seed')['auc'].mean()
                per_o = s.groupby('seed')['auc_oracle'].mean()
                rows.append(dict(
                    labelling=lab, set=fset, dim=dim,
                    n_features=int(s['n_features'].max()),
                    mean_over_seeds=float(per.mean()),
                    sd_over_seeds=float(per.std(ddof=1)),
                    mean_oracle=float(per_o.mean()),
                    n_patients=int(s['patient'].nunique()),
                    n_seeds=int(s['seed'].nunique())))
    return pd.DataFrame(rows)


def holm(ps):
    ps = np.asarray(ps, float)
    n = len(ps)
    order = np.argsort(ps)
    adj = np.empty(n)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (n - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def feature_paired(auc):
    """The paired set differences over the 22 patients on seed-averaged AUCs.

    Holm is applied within each (comparison, labelling) family of the two
    dimensions.
    """
    import pandas as pd
    rows = []
    for lab in LABELLINGS:
        for dim in DIMS:
            s = auc[(auc['labelling'] == lab) & (auc['dim'] == dim)]
            piv = s.pivot_table(index='patient', columns='set', values='auc',
                                aggfunc='mean')
            for name, hi_s, lo_s in COMPARISONS:
                if hi_s not in piv or lo_s not in piv:
                    continue
                pp = piv[[hi_s, lo_s]].dropna()
                a = pp[hi_s].to_numpy(float)
                b = pp[lo_s].to_numpy(float)
                if len(a) < 3:
                    continue
                lo, hi = p2.boot_mean_ci(a - b)
                pw, _ = p2.wilcoxon_pratt(a, b)
                rows.append(dict(
                    comparison=name, labelling=lab, dim=dim,
                    mean_hi=float(a.mean()), mean_lo=float(b.mean()),
                    mean_diff=float((a - b).mean()), ci_lo=lo, ci_hi=hi,
                    wilcoxon_p=pw, holm_p=np.nan,
                    rank_biserial=float(p2.pratt_rank_biserial(a, b)),
                    n_up=int((a > b).sum()), n_patients=int(len(a))))
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    for (name, lab), idx in df.groupby(['comparison', 'labelling']).groups \
            .items():
        idx = list(idx)
        df.loc[idx, 'holm_p'] = holm(df.loc[idx, 'wilcoxon_p'].to_numpy())
    return df


# =============================================================================
# FIGURES
# =============================================================================

def make_figures(cdf, pm, od, ov, f0_list):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    colors = {'C1': '#0072B2', 'C2': '#D55E00', 'C3': '#009E73',
              'C4': '#CC79A7'}

    # ---- A: contrast by condition ---------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    axes = np.atleast_1d(axes).ravel()
    for ax, nm in zip(axes, READINGS):
        w = 0.2
        for k, cond in enumerate(CONDITIONS):
            s = cdf[(cdf['reading'] == nm) & (cdf['condition'] == cond)]
            s = s.set_index('f0').reindex(f0_list)
            m = s['mean_effect'].to_numpy(float)
            lo = m - s['ci_lo'].to_numpy(float)
            hi = s['ci_hi'].to_numpy(float) - m
            ax.bar(np.arange(len(f0_list)) + (k - 1.5) * w, m, w,
                   yerr=np.vstack([lo, hi]), capsize=2, color=colors[cond],
                   label=cond)
        ax.axhline(0, color='0.4', lw=0.8)
        ax.set_xticks(np.arange(len(f0_list)))
        ax.set_xticklabels([f'{f:g}' for f in f0_list])
        ax.set_title(READING_LABEL[nm], fontsize=10)
        ax.set_xlabel('f0 (Hz)')
    axes[0].set_ylabel('ictal - interictal, in interictal SD')
    axes[0].legend(fontsize=8, ncol=2)
    axes[-1].axis('off')
    fig.suptitle('PROMPT 099 - class contrast of each reading by condition '
                 'and frequency (mean over 22 patients, 95 % CI)')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'contrast_by_condition.png', dpi=130)
    plt.close(fig)

    # ---- C: pair maps ----------------------------------------------------
    shown = ['in_step', 'lead', 'joint']
    fig, axes = plt.subplots(len(shown), 2 * len(f0_list),
                             figsize=(3.0 * 2 * len(f0_list),
                                      2.9 * len(shown)))
    for i, nm in enumerate(shown):
        for k, (cond, f0) in enumerate([(c, f) for f in f0_list
                                        for c in ('C1', 'C4')]):
            ax = axes[i, k]
            M = np.full((N_CH, N_CH), np.nan)
            s = pm[(pm['reading'] == nm) & (pm['condition'] == cond)
                   & (pm['f0'] == f0)]
            for r in s.itertuples():
                M[r.ch_a - 1, r.ch_b - 1] = r.mean_contrast
                M[r.ch_b - 1, r.ch_a - 1] = r.mean_contrast
            v = np.nanmax(np.abs(M)) or 1.0
            im = ax.imshow(M, cmap='RdBu_r', vmin=-v, vmax=v)
            ax.set_xticks(range(N_CH))
            ax.set_xticklabels(range(1, N_CH + 1), fontsize=6)
            ax.set_yticks(range(N_CH))
            ax.set_yticklabels(range(1, N_CH + 1), fontsize=6)
            ax.set_title(f'{READING_LABEL[nm]}, {cond}, {f0:g} Hz',
                         fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle('PROMPT 099 - mean ictal-minus-interictal contrast per '
                 'channel pair (interictal SD units)')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'pair_maps.png', dpi=120)
    plt.close(fig)

    # ---- D: onset paths --------------------------------------------------
    fig, axes = plt.subplots(len(READINGS), len(f0_list),
                             figsize=(3.4 * len(f0_list),
                                      2.1 * len(READINGS)), sharex=True)
    for i, nm in enumerate(READINGS):
        for k, f0 in enumerate(f0_list):
            ax = axes[i, k]
            s = od[(od['reading'] == nm) & (od['f0'] == f0)]
            if len(s):
                g = s.groupby('offset_s')['value']
                off = np.array(sorted(s['offset_s'].unique()))
                mu = g.mean().reindex(off).to_numpy(float)
                sd = g.std(ddof=1).reindex(off).to_numpy(float)
                nn = g.count().reindex(off).to_numpy(float)
                ok = nn >= 3
                ax.plot(off[ok], mu[ok], color='tab:red', lw=1.2)
                ax.fill_between(off[ok], (mu - sd)[ok], (mu + sd)[ok],
                                color='tab:red', alpha=0.2)
            ax.axvline(0, color='0.4', lw=0.8)
            if i == 0:
                ax.set_title(f'{f0:g} Hz', fontsize=9)
            if k == 0:
                ax.set_ylabel(READING_LABEL[nm], fontsize=8)
            if i == len(READINGS) - 1:
                ax.set_xlabel('s from onset')
    fig.suptitle('PROMPT 099 - readings under C4 through a seizure, mean '
                 'over pairs and seizures (band: SD over seizures)')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'onset_paths.png', dpi=120)
    plt.close(fig)

    # ---- E: feature ladder ----------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, lab in zip(np.atleast_1d(axes).ravel(), LABELLINGS):
        w = 0.38
        for k, dim in enumerate(DIMS):
            vals, errs = [], []
            for fset in FEATURE_SETS:
                s = ov[(ov['labelling'] == lab) & (ov['set'] == fset)
                       & (ov['dim'] == dim)]
                vals.append(float(s['mean_over_seeds'].iloc[0])
                            if len(s) else np.nan)
                errs.append(float(s['sd_over_seeds'].iloc[0])
                            if len(s) else 0.0)
            ax.bar(np.arange(len(FEATURE_SETS)) + (k - 0.5) * w, vals, w,
                   yerr=errs, capsize=2, label=f'dim {dim}')
        ax.axhline(0.5, color='0.4', lw=0.8)
        ax.axhline(P2REV02_LDA_BAR, color='tab:green', lw=0.9, ls='--',
                   label=f'P2REV-02 {P2REV02_LDA_BAR}')
        ax.axhline(P095_SHIFTED_BACK, color='tab:purple', lw=0.9, ls=':',
                   label=f'PROMPT 095 {P095_SHIFTED_BACK}')
        ax.set_xticks(np.arange(len(FEATURE_SETS)))
        ax.set_xticklabels(FEATURE_SETS)
        ax.set_title(f'{lab} labelling', fontsize=10)
    np.atleast_1d(axes).ravel()[0].set_ylabel('mean AUC over 22 patients')
    np.atleast_1d(axes).ravel()[0].legend(fontsize=8)
    fig.suptitle('PROMPT 099 - shrinkage LDA, leave one patient out, '
                 'mean over seeds 0-9')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'feature_ladder.png', dpi=130)
    plt.close(fig)


# =============================================================================
# SUMMARY
# =============================================================================

def _tbl(L, header, rows):
    L.append('| ' + ' | '.join(header) + ' |')
    L.append('|' + '---|' * len(header))
    for r in rows:
        L.append('| ' + ' | '.join(r) + ' |')


def write_summary(tests, cdf, wdf, pm, ov, fp, f0_list):
    L = []
    a = L.append
    a('# PROMPT 099 - Fed E/I units, coupled in pairs: sharing, restraining, '
      'and both')
    a('')
    a(f"**Generated:** {tests['generated'][:10]}")
    a('**Script:** `scripts/prompt099_fed_pair_coupling.py`')
    a('**Depends on:** PROMPT 097 (the unit, its calibration, the window '
      'cache, the guards); PROMPT 098 (the band-power recursion)')
    a('')
    a('Two channels, each with its own fed E/I unit from PROMPT 097 (Method '
      'A, primary cell $\\theta = g = 0.2$), with two wires added between '
      'them and each switched on and off: sharing passes excitation between '
      'the two excitatory qubits, restraining lets each inhibitory qubit push '
      'back on the other channel\'s excitatory qubit. Qubit order is '
      'E1, I1, E2, I2. The sharing wire is')
    a('')
    a('$$U_{\\text{share}} = \\exp\\!\\left[-\\,\\frac{i J}{2}'
      '\\left(X_{E1} X_{E2} + Y_{E1} Y_{E2}\\right)\\right], \\qquad '
      f'J = {J_SHARE}$$')
    a('')
    a('and restraining is PROMPT 097\'s push-back Kraus pair with the '
      'control and the target on different channels,')
    a('')
    a('$$K_0 = |0\\rangle\\langle 0|_{\\text{ctrl}} + '
      '\\begin{pmatrix} 1 & 0 \\\\ 0 & \\sqrt{1-g_x}\\end{pmatrix}'
      '_{\\text{tgt}} |1\\rangle\\langle 1|_{\\text{ctrl}}, \\qquad '
      'K_1 = \\begin{pmatrix} 0 & \\sqrt{g_x} \\\\ 0 & 0 \\end{pmatrix}'
      '_{\\text{tgt}} |1\\rangle\\langle 1|_{\\text{ctrl}}, \\qquad '
      f'g_x = {G_CROSS}$$')
    a('')
    a('applied I1 onto E2 then I2 onto E1. The readings, as means over time '
      'after the burn-in, are the four levels and')
    a('')
    a('$$\\text{in-step} = \\tfrac{1}{2}\\langle X_{E1} X_{E2} + '
      'Y_{E1} Y_{E2}\\rangle, \\qquad \\text{lead} = \\tfrac{1}{2}\\langle '
      'X_{E1} Y_{E2} - Y_{E1} X_{E2}\\rangle, \\qquad \\text{joint} = '
      '\\langle n_{E1} n_{E2}\\rangle - p_{E1} p_{E2}$$')
    a('')
    a('and the classical twin is PROMPT 098\'s recursion')
    a('')
    a('$$a_n = \\sqrt{1-\\gamma}\\,\\left(a_{n-1} + x_n '
      'e^{-i\\varphi_n}\\right), \\qquad a_{-1} = 0$$')
    a('')
    a('with readings $|a^{(1)}_n|^2$, $|a^{(2)}_n|^2$, '
      '$\\operatorname{Re}(a^{(1)}_n \\overline{a^{(2)}_n})$ and '
      '$\\operatorname{Im}(a^{(1)}_n \\overline{a^{(2)}_n})$, and the band '
      'covariance $\\operatorname{mean}_n(a^{(j)}_n \\overline{a^{(k)}_n})$ '
      'as a 16x16 real symmetric matrix.')
    a('')
    s = tests['settings']
    a(f"Conventions: {tests['n_patients']} patients, "
      f"{tests['n_windows']} windows, {N_CH} channels, "
      f"{N_PAIRS} pairs, $\\gamma$ = {s['gamma']}, $f_0$ = "
      + ', '.join(f'{f:g}' for f in f0_list) + ' Hz, burn-in '
      f"{s['burn_in_sec']} s, exact 16x16 density-matrix simulation, "
      '$\\eta$ taken from PROMPT 097 and nothing fitted in the simulation. '
      'Strict labelling primary, preictal-inclusive secondary, '
      '`select_windows`, seeds 0-9, leave one patient out, 2000-resample '
      'bootstrap CI with rng 42, Wilcoxon exact with Pratt, rank-biserial. '
      'This prompt is exploratory: no verdicts, and no mechanism is proposed '
      'for any result.')
    a('')
    a('---')
    a('')
    a('## Guards')
    a('')
    g = tests['guard1']
    a(f"**Guard 1 - PROMPT 097's guards 1, 2 and 3, by import.** "
      f"{g['g097_1']['n_windows']} windows rebuilt from the EDFs, largest "
      f"absolute difference between the recomputed 8x8 Ledoit-Wolf "
      f"covariance and the cached row "
      f"{g['g097_1']['max_abs_cov_diff']:.3e} (tolerance "
      f"{g['g097_1']['tol']:g}), {g['g097_1']['meta_mismatches']} metadata "
      f"mismatches, counts match {g['g097_1']['count_match']}; PROMPT 097's "
      f"cached samples equal the fresh rebuild to "
      f"{g['cache_max_dev']:.3e} with padding "
      f"{g['cache_pad_max']:.3e}. PROMPT 097's guard 2 (its four steps on "
      f"1000 random two-qubit density matrices): worst trace error "
      f"{g['g097_2_worst_trace']:.3e}, smallest eigenvalue "
      f"{g['g097_2_min_eig']:.3e}. PROMPT 097's guard 3 (resonance): mean "
      f"$p_E$ {g['g097_3_on']:.6f} at 10 Hz and {g['g097_3_off']:.3e} at "
      f"20 Hz, $p_I$ exactly 0.")
    a('')
    g = tests['guard2']
    a(f"**Guard 2 - the new operations are valid.** On "
      f"{g['n_density_matrices']} random four-qubit density matrices: "
      + '; '.join(f"{k} trace error {v['trace_err']:.3e}, smallest "
                  f"eigenvalue {v['min_eig']:.3e}"
                  for k, v in g['per_step'].items())
      + f" (tolerances {g['trace_tol']:g} and {g['eig_tol']:g}). Over the "
      f"full run the worst trace error was "
      f"{tests['run']['worst_trace_err']:.3e} and the smallest sampled "
      f"eigenvalue {tests['run']['min_eig']:.3e}.")
    a('')
    g = tests['guard3']
    a(f"**Guard 3 - C1 reproduces PROMPT 097.** {g['n_compared']} "
      f"per-patient means of $p_E$ and $p_I$ (22 patients x 4 frequencies x "
      f"3 window kinds x 2 levels) against "
      f"`results/prompt097/patient_means.csv.gz`: largest absolute "
      f"difference {g['max_abs_diff_rounded']:.3e} with both sides rounded "
      f"to {g['decimals']} decimals as PROMPT 098's guard 2 did (tolerance "
      f"{g['tol']:g}), {g['max_abs_diff_unrounded']:.3e} unrounded, "
      f"{g['n_missing']} rows missing from the reference. The per-window "
      f"means are recomputed at float64 for this guard: the run stores its "
      f"readings as float32, as PROMPT 097 stores $p_E$, and that cast "
      f"moves a patient mean by up to "
      f"{g['max_abs_float64_minus_float32']:.3e}, which is inside the "
      f"5e-09 half-step of the reference table but enough to tip "
      f"{g['n_float32_rounding_flips']} of the {g['n_compared']} means "
      f"into the neighbouring 8-decimal value "
      f"({g['max_abs_diff_rounded_float32']:.3e} rounded, "
      f"{g['max_abs_diff_unrounded_float32']:.3e} unrounded on the stored "
      f"float32 readings). The readings used by analyses A to E are those "
      f"float32 values.")
    a('')
    g = tests['guard4']
    a(f"**Guard 4 - C1 is a product.** {g['n_windows']} windows and the "
      f"pairs {', '.join(g['pairs'])} at $f_0$ = {g['f0']:g} Hz: the "
      f"four-qubit run with both wires off against the product-state "
      f"shortcut, largest absolute difference over all seven readings "
      f"{g['worst_abs_diff']:.3e} (tolerance {g['tol']:g}), largest "
      f"absolute joint reading {g['worst_abs_joint']:.3e}. The channel "
      f"simulation's $p_E$ and $p_I$ are identical to PROMPT 097's "
      f"`simulate()` to "
      f"{max(g['channel_sim_identical_to_097'].values()):.3e}. With the "
      f"run's float32 recording of $p_E$ the same comparison gives "
      f"{g['worst_abs_diff_float32']:.3e}, which is that rounding and not "
      f"the product structure.")
    a('')
    g = tests['guard5']
    a(f"**Guard 5 - the twin is the small-pump limit.** {g['n_windows']} "
      f"windows, pair {g['pair']}, $\\eta$ = {g['eta']:g}, couplings and "
      f"wires off: the C1 in-step and lead readings divided by "
      f"$(\\eta/2)^2$ are {g['worst_ratio_dev_from_2']:.3e} from exactly 2 "
      f"times the twin's Re and Im readings, the factor 2 being the "
      f"$\\tfrac{{1}}{{2}}(XX+YY)$ normalisation of the quantum readings. "
      f"With it removed, {g['n_failed']} of 400 series fail the 1 % "
      f"relative bar and the worst relative difference is "
      f"{g['worst_rel_after_factor2']:.3e}, the series outside 1 % being "
      f"covered by the absolute clause. The band power taken from the "
      f"series equals PROMPT 098's `rung0_values` to "
      f"{g['band_power_series_vs_rung0_max_rel']:.3e} relative.")
    a('')
    g = tests['guard6']
    a(f"**Guard 6 - the architect's reference values.** Fixed artificial "
      f"input, $f_0$ = {g['f0']:g} Hz, $\\eta$ = {g['eta']:g}, burn-in "
      f"{g['burn']} samples, reproduced before any EEG was touched; the "
      f"largest absolute deviation over all four conditions and six values "
      f"is {g['worst_abs_dev']:.4f} (tolerance {g['tol']:g}) and every lead "
      f"sign agrees:")
    a('')
    _tbl(L, ['condition', '$p_{E1}$', '$p_{I1}$', '$p_{E2}$', '$p_{I2}$',
             'in-step', 'lead', 'worst dev'],
         [[c] + [f"{g['per_condition'][c]['got'][k]:.4f} "
                 f"({G6_REF[c][k]:+.3f})" for k in G6_KEYS]
          + [f"{g['per_condition'][c]['worst_abs_dev']:.4f}"]
          for c in CONDITIONS])
    a('')
    a(f"The product shortcut on the same input agrees with the four-qubit C1 "
      f"to {g['shortcut_max_abs_dev']:.3e}.")
    a('')
    a('---')
    a('')
    a('## A. Class contrast of each reading')
    a('')
    a('Per patient and pair, the ictal mean minus the interictal mean '
      'divided by the interictal standard deviation, averaged over the 28 '
      'pairs; then the mean over the 22 patients, with how many share its '
      'sign.')
    for nm in READINGS:
        a('')
        a(f'### {READING_LABEL[nm]}')
        a('')
        rows = []
        for cond in CONDITIONS:
            for f0 in f0_list:
                r = cdf[(cdf['reading'] == nm) & (cdf['condition'] == cond)
                        & (cdf['f0'] == f0)]
                if not len(r):
                    continue
                r = r.iloc[0]
                rows.append([cond, f'{f0:g}', f"{r['mean_effect']:+.4f}",
                             f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]",
                             f"{r['n_same_sign']}/{r['n_patients']}",
                             f"{r['wilcoxon_p']:.4g}",
                             f"{r['rank_biserial']:+.3f}"])
        _tbl(L, ['condition', '$f_0$ (Hz)', 'mean effect', '95 % CI',
                 'same sign', 'Wilcoxon p', '$r_{rb}$'], rows)
    a('')
    a('## B. What each wire changes')
    a('')
    a('Per patient the mean over that kind of window and over the 28 pairs, '
      'then the four contrasts paired over patients. The interaction is '
      'C4 - (C2 + C3 - C1).')
    for kind in ('interictal', 'ictal'):
        a('')
        a(f'### {kind}')
        a('')
        rows = []
        for nm in READINGS:
            for f0 in f0_list:
                r = wdf[(wdf['reading'] == nm) & (wdf['f0'] == f0)
                        & (wdf['kind'] == kind)]
                if not len(r):
                    continue
                r = r.iloc[0]
                rows.append([READING_LABEL[nm], f'{f0:g}']
                            + [f"{r[k]:+.5f}" for k, *_ in WIRE_EFFECTS]
                            + [f"{r['interaction_n_same_sign']}/"
                               f"{r['n_patients']}"])
        _tbl(L, ['reading', '$f_0$ (Hz)', 'C2 - C1', 'C3 - C1', 'C4 - C1',
                 'interaction', 'interaction same sign'], rows)
    a('')
    a('## C. Which pairs')
    a('')
    a('`pair_maps.csv` holds the 8x8 map of the mean contrast and its SD '
      'over patients for every reading, condition and frequency; '
      '`figures/pair_maps.png` shows the in-step, lead and joint maps under '
      'C1 and C4. The strongest and weakest pairs under C4:')
    a('')
    rows = []
    for nm in ('in_step', 'lead', 'joint'):
        for f0 in f0_list:
            s = pm[(pm['reading'] == nm) & (pm['condition'] == 'C4')
                   & (pm['f0'] == f0)]
            if not len(s):
                continue
            hi = s.loc[s['mean_contrast'].idxmax()]
            lo = s.loc[s['mean_contrast'].idxmin()]
            rows.append([READING_LABEL[nm], f'{f0:g}',
                         f"{int(hi['ch_a'])}-{int(hi['ch_b'])}",
                         f"{hi['mean_contrast']:+.4f}",
                         f"{int(lo['ch_a'])}-{int(lo['ch_b'])}",
                         f"{lo['mean_contrast']:+.4f}",
                         f"{s['mean_contrast'].mean():+.4f}",
                         f"{s['sd_over_patients'].mean():.4f}"])
    _tbl(L, ['reading', '$f_0$ (Hz)', 'largest pair', 'value',
             'smallest pair', 'value', 'mean over pairs',
             'mean SD over patients'], rows)
    a('')
    a('## D. Through a seizure')
    a('')
    a('`onset_paths.csv` holds, for every seizure, the preictal then the '
      'ictal tiles in time order with the mean over the 28 pairs of each '
      'reading under C4 at each frequency, aligned to the start of the first '
      'ictal tile. `figures/onset_paths.png` shows the mean and the spread '
      'over seizures.')
    a('')
    rows = []
    for nm in READINGS:
        for f0 in f0_list:
            s = tests['onset'].get(f'{nm}|{f0:g}')
            if not s:
                continue
            rows.append([READING_LABEL[nm], f'{f0:g}']
                        + [('-' if v is None else f'{v:+.5f}')
                           for v in s['means']])
    _tbl(L, ['reading', '$f_0$ (Hz)'] + [f'{int(o):+d} s'
                                         for o in tests['onset_offsets']],
         rows)
    a('')
    a('## E. As classifier features')
    a('')
    a('Shrinkage LDA (`run_fold_lda`), leave one patient out, full and '
      'reduced to 36 dimensions by StandardScaler then PCA fitted on the '
      'training fold. T0 is the twin\'s band power (8 x 4, log) with its '
      'in-step and lead parts (28 x 2 x 4); T0-TS is the tangent-space '
      'features of the four band covariances; C1 to C4 are the seven '
      'readings x 28 pairs x 4 frequencies with the levels log-transformed. '
      f'Reference only: the P2REV-02 bar {P2REV02_LDA_BAR} and PROMPT 095\'s '
      f'shifted-back covariance {P095_SHIFTED_BACK}.')
    for lab in LABELLINGS:
        a('')
        a(f'### {lab} labelling')
        a('')
        rows = []
        for fset in FEATURE_SETS:
            for dim in DIMS:
                r = ov[(ov['labelling'] == lab) & (ov['set'] == fset)
                       & (ov['dim'] == dim)]
                if not len(r):
                    continue
                r = r.iloc[0]
                rows.append([fset, dim, str(int(r['n_features'])),
                             f"{r['mean_over_seeds']:.4f}",
                             f"{r['sd_over_seeds']:.4f}",
                             f"{r['mean_oracle']:.4f}"])
        _tbl(L, ['set', 'dim', 'features', 'mean AUC', 'SD over seeds',
                 'oracle'], rows)
    a('')
    a('Paired over the 22 patients on seed-averaged AUCs, Holm applied '
      'within each (comparison, labelling) family of the two dimensions:')
    for lab in LABELLINGS:
        a('')
        a(f'### {lab} labelling')
        a('')
        rows = []
        for name, _, _ in COMPARISONS:
            for dim in DIMS:
                r = fp[(fp['comparison'] == name) & (fp['labelling'] == lab)
                       & (fp['dim'] == dim)]
                if not len(r):
                    continue
                r = r.iloc[0]
                rows.append([name, dim, f"{r['mean_hi']:.4f}",
                             f"{r['mean_lo']:.4f}",
                             f"{r['mean_diff']:+.4f}",
                             f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]",
                             f"{r['wilcoxon_p']:.4g}",
                             f"{r['holm_p']:.4g}",
                             f"{r['rank_biserial']:+.3f}",
                             f"{int(r['n_up'])}/{int(r['n_patients'])}"])
        _tbl(L, ['comparison', 'dim', 'mean A', 'mean B', 'difference',
                 '95 % CI', 'Wilcoxon p', 'Holm p', '$r_{rb}$', 'up'], rows)
    a('')
    a('## Figures')
    a('')
    a('- `figures/contrast_by_condition.png` - analysis A, every reading by '
      'condition and frequency.')
    a('- `figures/pair_maps.png` - analysis C, the 8x8 pair maps of in-step, '
      'lead and joint under C1 and C4.')
    a('- `figures/onset_paths.png` - analysis D, the readings under C4 '
      'through a seizure.')
    a('- `figures/feature_ladder.png` - analysis E, every feature set at '
      'both dimensions and both labellings.')
    a('')
    c = tests['cost_rule']
    a(f"Runtime {tests['runtime_s']:.0f} s "
      f"({tests['runtime_s'] / 3600.0:.2f} h). Cost rule: projected "
      f"{c['projected_hours']:.2f} h against the {c['bar_hours']:g} h bar, "
      f"so the run used {c['branch']} ({tests['n_windows']} windows).")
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


def load_eta097():
    """PROMPT 097's calibrated eta at full precision."""
    j = P097_DIR / 'cache' / 'calibration.json'
    if j.exists():
        d = json.loads(j.read_text())
        return {f0: float(d['eta'][str(f0)]) for f0 in F0_LIST}, str(j)
    import pandas as pd
    c = pd.read_csv(P097_DIR / 'calibration.csv')
    return ({float(r.f0): float(r.eta) for r in c.itertuples()},
            str(P097_DIR / 'calibration.csv'))


def fail(tests, which, payload):
    tests[which] = payload
    tests['stopped_at'] = which
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / 'tests.json').write_text(
        json.dumps(tests, indent=1, default=str), encoding='utf-8')
    log(f'{which} FAILED - tests.json written, stopping')
    return 1


def onset_summary(od, f0_list):
    """The offsets present and, per reading and frequency, the mean over
    seizures at each offset (for the SUMMARY table)."""
    if not len(od):
        return [], {}
    offs = sorted(od['offset_s'].unique())
    offs = [o for o in offs if int((od['offset_s'] == o).sum()) >= 3 * 28]
    offs = offs[:8]
    out = {}
    for nm in READINGS:
        for f0 in f0_list:
            s = od[(od['reading'] == nm) & (od['f0'] == f0)]
            g = s.groupby('offset_s')['value'].mean()
            out[f'{nm}|{f0:g}'] = dict(
                means=[float(g[o]) if o in g.index else None for o in offs])
    return [float(o) for o in offs], out


def projection(results, n_total, n_workers):
    core_s = float(sum(r['seconds'] for r in results))
    n_win = int(sum(r['n_windows'] for r in results))
    per_win = core_s / max(1, n_win)
    return dict(core_seconds=round(core_s, 1), n_windows_measured=n_win,
                core_seconds_per_window=round(per_win, 3),
                n_windows_total=int(n_total), n_workers=int(n_workers),
                projected_hours=per_win * n_total / max(1, n_workers)
                / 3600.0, bar_hours=COST_RULE_HOURS)


def main() -> int:
    import os
    t_run = time.time()
    ap = argparse.ArgumentParser(description='PROMPT 099 fed pair coupling')
    ap.add_argument('--subjects', type=str, default='')
    ap.add_argument('--jobs', type=int, default=-1)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--skip-guard1', action='store_true')
    ap.add_argument('--skip-run', action='store_true')
    ap.add_argument('--skip-score', action='store_true')
    ap.add_argument('--limit-windows', action='store_true')
    args = ap.parse_args()

    for d in (OUT_DIR, CACHE_DIR, SHARD_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    all_subjects = sorted(p.stem for p in p2.CACHE_DIR.glob('chb*.npz'))
    subjects = ([s.strip() for s in args.subjects.split(',') if s.strip()]
                if args.subjects else all_subjects)
    n_workers = os.cpu_count() if args.jobs < 0 else args.jobs
    runner = make_runner(args.jobs)
    etas, eta_src = load_eta097()
    stage = {}
    tests = dict(
        generated=f'{datetime.now():%Y-%m-%dT%H:%M:%S}',
        expectation=('Jim 2026-11-28: "my expectation is mostly just looking '
                     'for measurable patterns in the data, the specific '
                     'dynamics are hard to predict"'),
        exploratory=True, n_patients=len(subjects), subjects=subjects,
        dry_run=bool(args.dry_run),
        settings=dict(gamma=GAMMA, f0=F0_LIST, theta=PRIMARY_CELL[0],
                      g=PRIMARY_CELL[1], J=J_SHARE, g_cross=G_CROSS,
                      burn_in_sec=BURN_IN_SEC, conditions=CONDITIONS,
                      readings=READINGS, n_pairs=N_PAIRS,
                      eta={str(f0): etas[f0] for f0 in F0_LIST},
                      eta_source=eta_src, win_block=WIN_BLOCK,
                      pair_chunk=PAIR_CHUNK, eig_every=EIG_EVERY,
                      seeds=SEEDS, labellings=LABELLINGS,
                      feature_sets=FEATURE_SETS, dims=DIMS,
                      channels=list(QUANTUM_CHANNELS)))
    log(f'{len(all_subjects)} P2REV-02 cached patients; this run uses '
        f'{len(subjects)}: {", ".join(subjects)}')
    log(f'eta from {eta_src}: '
        + ', '.join(f'{f0:g} Hz {etas[f0]:.17g}' for f0 in F0_LIST))

    # ---- GUARD 6 (before any EEG) ---------------------------------------
    log('')
    log('GUARD 6: the architect\'s reference values on artificial input')
    t0 = time.time()
    g6 = guard_reference_values()
    for c in CONDITIONS:
        d = g6['per_condition'][c]
        log('  ' + c + ': ' + ' '.join(
            f"{k}={d['got'][k]:+.4f}({G6_REF[c][k]:+.3f})" for k in G6_KEYS)
            + f" worst dev {d['worst_abs_dev']:.4f}")
    log(f"  product shortcut agrees with the four-qubit C1 to "
        f"{g6['shortcut_max_abs_dev']:.3e}")
    log(f"  worst deviation {g6['worst_abs_dev']:.4f} (tol {G6_TOL:g}), "
        f"lead signs agree {g6['signs_ok']} "
        f"-> {'PASS' if g6['ok'] else 'FAIL'}")
    stage['guard6'] = round(time.time() - t0, 1)
    tests['guard6'] = g6
    if not g6['ok']:
        return fail(tests, 'guard6', g6)

    # ---- GUARD 2 ---------------------------------------------------------
    log('')
    log('GUARD 2: the new operations on random four-qubit density matrices')
    t0 = time.time()
    g2 = guard_new_operations()
    for k, v in g2['per_step'].items():
        log(f"  {k:16s} worst trace error {v['trace_err']:.3e}, smallest "
            f"eigenvalue {v['min_eig']:.3e}")
    log(f"  -> {'PASS' if g2['ok'] else 'FAIL'}")
    stage['guard2'] = round(time.time() - t0, 1)
    tests['guard2'] = g2
    if not g2['ok']:
        return fail(tests, 'guard2', g2)

    # ---- GUARD 1 ---------------------------------------------------------
    log('')
    log('GUARD 1: PROMPT 097 guards 1, 2 and 3, by import')
    t0 = time.time()
    g1p = CACHE_DIR / 'guard1.json'
    if args.skip_guard1 and g1p.exists():
        g1 = json.loads(g1p.read_text())
        log('  reusing the cached rebuild')
    else:
        res = [r for r in runner(t98.guard1_subject, subjects) if r]
        per = {r['subject']: r['guard1'] for r in res}
        g097_2 = u.guard_operations()
        g097_3 = u.guard_resonance()
        g1 = dict(
            g097_1=dict(
                n_patients=len(per),
                n_windows=int(sum(v['n_windows'] for v in per.values())),
                max_abs_cov_diff=float(max(v['max_abs_cov_diff']
                                           for v in per.values())),
                meta_mismatches=int(sum(v['meta_mismatches']
                                        for v in per.values())),
                preprocess_max_dev=float(max(v['preprocess_max_dev']
                                             for v in per.values())),
                count_match=bool(all(v['count_match']
                                     for v in per.values())),
                tol=p95.GUARD1_TOL,
                ok=bool(all(v['ok'] for v in per.values()))),
            cache_max_dev=float(max(r['cache_max_dev'] for r in res)),
            cache_pad_max=float(max(r['cache_pad_max'] for r in res)),
            length_mismatches=int(sum(r['length_mismatches'] for r in res)),
            g097_2=g097_2,
            g097_2_worst_trace=float(max(v['trace_err'] for v in
                                         g097_2['per_step'].values())),
            g097_2_min_eig=float(min(v['min_eig'] for v in
                                     g097_2['per_step'].values())),
            g097_3=g097_3,
            g097_3_on=float(g097_3['on']['mean_pE_tail']),
            g097_3_off=float(g097_3['off']['mean_pE_tail']),
            seconds=round(time.time() - t0, 1))
        g1['ok'] = bool(g1['g097_1']['ok'] and g097_2['ok'] and g097_3['ok']
                        and g1['cache_max_dev'] == 0.0
                        and g1['length_mismatches'] == 0)
        if not args.dry_run:
            g1p.write_text(json.dumps(g1, indent=1, default=str),
                           encoding='utf-8')
    log(f"  {g1['g097_1']['n_windows']} windows, max |cov - cached| "
        f"{g1['g097_1']['max_abs_cov_diff']:.3e} (tol "
        f"{g1['g097_1']['tol']:g}), {g1['g097_1']['meta_mismatches']} "
        f"metadata mismatches, counts match {g1['g097_1']['count_match']}")
    log(f"  PROMPT 097 cached samples vs rebuild {g1['cache_max_dev']:.3e}, "
        f"padding {g1['cache_pad_max']:.3e}, "
        f"{g1['length_mismatches']} length mismatches")
    log(f"  PROMPT 097 guard 2 worst trace error "
        f"{g1['g097_2_worst_trace']:.3e}, smallest eigenvalue "
        f"{g1['g097_2_min_eig']:.3e}; guard 3 mean p_E "
        f"{g1['g097_3_on']:.6f} at 10 Hz, {g1['g097_3_off']:.3e} at 20 Hz")
    log(f"  -> {'PASS' if g1['ok'] else 'FAIL'}")
    stage['guard1'] = g1.get('seconds')
    tests['guard1'] = g1
    if not g1['ok']:
        return fail(tests, 'guard1', g1)

    # ---- GUARD 4 ---------------------------------------------------------
    log('')
    log('GUARD 4: C1 is a product')
    t0 = time.time()
    g4 = guard_product(subjects[0], etas[10.0], 10.0)
    log(f"  {g4['subject']}, {g4['n_windows']} windows, pairs "
        f"{', '.join(g4['pairs'])}: largest absolute difference "
        f"{g4['worst_abs_diff']:.3e} (tol {G4_TOL:g}), largest joint "
        f"{g4['worst_abs_joint']:.3e}, float32 path "
        f"{g4['worst_abs_diff_float32']:.3e}, channel sim equals PROMPT "
        f"097 to {max(g4['channel_sim_identical_to_097'].values()):.3e} "
        f"-> {'PASS' if g4['ok'] else 'FAIL'}")
    stage['guard4'] = round(time.time() - t0, 1)
    tests['guard4'] = g4
    if not g4['ok']:
        return fail(tests, 'guard4', g4)

    # ---- GUARD 5 ---------------------------------------------------------
    log('')
    log('GUARD 5: the twin is the small-pump limit')
    t0 = time.time()
    g5 = guard_small_pump(subjects[0])
    log(f"  {g5['subject']}, {g5['n_windows']} windows, pair {g5['pair']}, "
        f"eta {g5['eta']:g}: ratio to the spec's statement is 2 to within "
        f"{g5['worst_ratio_dev_from_2']:.3e}; after the factor 2, worst "
        f"relative {g5['worst_rel_after_factor2']:.3e}, {g5['n_failed']} "
        f"series fail")
    log(f"  band power from the series vs rung0_values "
        f"{g5['band_power_series_vs_rung0_max_rel']:.3e} relative "
        f"-> {'PASS' if g5['ok'] else 'FAIL'}")
    stage['guard5'] = round(time.time() - t0, 1)
    tests['guard5'] = g5
    if not g5['ok']:
        return fail(tests, 'guard5', g5)

    # ---- THE RUN ---------------------------------------------------------
    n_total = int(sum(len(u.load_meta(s)['length']) for s in all_subjects))
    pj = CACHE_DIR / 'projection.json'
    proj = json.loads(pj.read_text()) if pj.exists() else None
    reduced = bool(args.limit_windows
                   or (proj is not None and not args.dry_run
                       and proj['projected_hours'] > COST_RULE_HOURS))
    keep = window_selection_union(subjects) if reduced else None
    branch = ('the union of the windows selected by seeds 0-9 under both '
              'labellings' if reduced else 'all windows')
    log('')
    log(f'cost rule: projected '
        + ('unknown (no dry run on record)' if proj is None
           else f"{proj['projected_hours']:.2f} h")
        + f' against the {COST_RULE_HOURS:g} h bar -> running on {branch}')
    jobs = make_jobs(subjects, etas, F0_LIST, keep=keep,
                     shard=not args.dry_run)
    log(f'running {len(jobs)} blocks of up to {WIN_BLOCK} windows x '
        f'{N_PAIRS} pairs x {len(F0_LIST)} frequencies x '
        f'{len(CONDITIONS)} conditions on {n_workers} workers')
    t_sim = time.time()
    runp = CACHE_DIR / 'run.pkl'
    if args.skip_run and runp.exists():
        with open(runp, 'rb') as fh:
            data = pickle.load(fh)
        log('  reusing the cached run')
        run_meta = json.loads((CACHE_DIR / 'run_meta.json').read_text())
    else:
        if not args.dry_run and not args.skip_run:
            for p in SHARD_DIR.glob('*.csv.gz'):
                p.unlink()
        results = [r for r in runner(pair_job, jobs) if r]
        proj_now = projection(results, n_total, n_workers)
        run_meta = dict(
            n_rows=int(sum(r['n_rows'] for r in results)),
            n_windows=int(sum(r['n_windows'] for r in results)),
            worst_trace_err=float(max(r['worst_trace_err']
                                      for r in results)),
            min_eig=float(min(r['min_eig'] for r in results)),
            seconds=round(time.time() - t_sim, 1),
            projection=proj_now,
            patient_seconds={s: round(sum(r['seconds'] for r in results
                                          if r['subject'] == s), 1)
                             for s in subjects},
            slowest_block=round(max(r['seconds'] for r in results), 1))
        data = merge_results(results, subjects)
        if not args.dry_run:
            with open(runp, 'wb') as fh:
                pickle.dump(data, fh, protocol=4)
            (CACHE_DIR / 'run_meta.json').write_text(
                json.dumps(run_meta, indent=1), encoding='utf-8')
        pj.write_text(json.dumps(proj_now, indent=1), encoding='utf-8')
        del results
    tests['run'] = run_meta
    tests['n_windows'] = run_meta['n_windows']
    tests['cost_rule'] = dict(
        branch=branch, reduced=bool(reduced), bar_hours=COST_RULE_HOURS,
        projected_hours=(run_meta['projection']['projected_hours']
                         if proj is None
                         else float(proj['projected_hours'])),
        measured=run_meta['projection'])
    stage['simulation'] = run_meta['seconds']
    log(f"  {run_meta['n_windows']} windows in {run_meta['seconds']:.0f}s; "
        f"worst trace error {run_meta['worst_trace_err']:.3e}, smallest "
        f"sampled eigenvalue {run_meta['min_eig']:.3e}")
    log(f"  measured {run_meta['projection']['core_seconds_per_window']:.2f} "
        f"core-s per window -> {run_meta['projection']['projected_hours']:.2f}"
        f" h for {n_total} windows on {n_workers} workers")

    if args.dry_run:
        _dry_run_report(data, tests, run_meta)
        log(f'dry run done in {time.time() - t_run:.0f}s')
        return 0

    # ---- GUARD 3 ---------------------------------------------------------
    log('')
    log('GUARD 3: C1 reproduces PROMPT 097')
    t0 = time.time()
    g3 = guard_reproduce_097(data, F0_LIST, runner, etas)
    log(f"  {g3['n_compared']} patient means compared from the float64 "
        f"per-window means, max |diff| "
        f"{g3['max_abs_diff_rounded']:.3e} rounded to {g3['decimals']} "
        f"decimals (tol {G3_TOL:g}), {g3['max_abs_diff_unrounded']:.3e} "
        f"unrounded, {g3['n_missing']} missing "
        f"-> {'PASS' if g3['ok'] else 'FAIL'}")
    log(f"  on the run's float32 readings the same comparison gives "
        f"{g3['max_abs_diff_rounded_float32']:.3e} rounded and "
        f"{g3['max_abs_diff_unrounded_float32']:.3e} unrounded; "
        f"{g3['n_float32_rounding_flips']} of {g3['n_compared']} means "
        f"sit on a rounding midpoint, worst cast effect "
        f"{g3['max_abs_float64_minus_float32']:.3e}")
    stage['guard3'] = round(time.time() - t0, 1)
    tests['guard3'] = g3
    if not g3['ok']:
        return fail(tests, 'guard3', g3)

    # ---- ANALYSIS --------------------------------------------------------
    import pandas as pd
    log('')
    log('analysis A to D')
    t_an = time.time()
    ppm, tpm = patient_tables(data, F0_LIST)
    cmap = per_pair_contrast(data, F0_LIST)
    cdf = contrast_table(cmap, F0_LIST)
    pm = pair_map_table(cmap, F0_LIST)
    wdf = wire_effect_table(data, F0_LIST)
    od = onset_table(data, F0_LIST)
    offs, osum = onset_summary(od, F0_LIST)
    tests['onset_offsets'] = offs
    tests['onset'] = osum
    stage['analysis_a_to_d'] = round(time.time() - t_an, 1)
    for nm in READINGS:
        s = cdf[(cdf['reading'] == nm) & (cdf['condition'] == 'C4')]
        log(f"  contrast {nm:8s} C4: "
            + ' '.join(f"{r['f0']:g}Hz {r['mean_effect']:+.3f}"
                       f"({r['n_same_sign']}/{r['n_patients']})"
                       for _, r in s.iterrows()))

    log('')
    log('analysis E: feature scoring')
    t_sc = time.time()
    aucp = CACHE_DIR / 'feature_auc.pkl'
    if args.skip_score and aucp.exists():
        auc = pd.read_pickle(aucp)
        log('  reusing the cached scoring')
    else:
        feat = build_features(data, F0_LIST)
        fp_path = CACHE_DIR / 'features.pkl'
        with open(fp_path, 'wb') as fh:
            pickle.dump(feat, fh, protocol=4)
        del feat
        cells = [(str(fp_path), lab, seed, F0_LIST)
                 for lab in LABELLINGS for seed in SEEDS]
        out = runner(score_cell, cells)
        auc = pd.DataFrame([r for rows in out for r in rows])
        auc.to_pickle(aucp)
    ov = feature_overall(auc)
    fpt = feature_paired(auc)
    stage['scoring'] = round(time.time() - t_sc, 1)
    for lab in LABELLINGS:
        for dim in DIMS:
            s = ov[(ov['labelling'] == lab) & (ov['dim'] == dim)]
            log(f"  {lab:8s} dim {dim:4s}: "
                + ' '.join(f"{r['set']} {r['mean_over_seeds']:.4f}"
                           for _, r in s.iterrows()))

    log('')
    log('writing tables and figures')
    t_w = time.time()
    ppm.round(8).to_csv(OUT_DIR / 'pair_patient_means.csv.gz', index=False)
    tpm.round(8).to_csv(OUT_DIR / 'twin_patient_means.csv.gz', index=False)
    cdf.round(8).to_csv(OUT_DIR / 'contrast.csv', index=False)
    wdf.round(8).to_csv(OUT_DIR / 'wire_effects.csv', index=False)
    pm.round(8).to_csv(OUT_DIR / 'pair_maps.csv', index=False)
    od.round(8).to_csv(OUT_DIR / 'onset_paths.csv', index=False)
    auc.to_csv(OUT_DIR / 'feature_auc.csv', index=False)
    ov.round(8).to_csv(OUT_DIR / 'feature_overall.csv', index=False)
    fpt.round(8).to_csv(OUT_DIR / 'feature_paired_tests.csv', index=False)
    head_pair = ('patient,file,start,kind,ch_a,ch_b,f0,condition,'
                 + ','.join(READINGS) + '\n')
    head_twin = ('patient,file,start,kind,ch_a,ch_b,f0,'
                 + ','.join(TWIN_READINGS) + '\n')
    sz1 = concat_shards('pair', CACHE_DIR / 'pair_readings.csv.gz',
                        head_pair, subjects)
    sz2 = concat_shards('twin', CACHE_DIR / 'twin_readings.csv.gz',
                        head_twin, subjects)
    tests['cache_bytes'] = dict(pair_readings=int(sz1),
                                twin_readings=int(sz2))
    log(f"  cache/pair_readings.csv.gz {sz1 / 2**20:.1f} MB "
        f"({run_meta['n_rows']} rows), cache/twin_readings.csv.gz "
        f"{sz2 / 2**20:.1f} MB")
    make_figures(cdf, pm, od, ov, F0_LIST)
    stage['tables_and_figures'] = round(time.time() - t_w, 1)

    stage['total'] = round(sum(v for v in stage.values() if v), 1)
    tests['stage_seconds'] = stage
    tests['runtime_s'] = stage['total']
    tests['wall_seconds_this_invocation'] = round(time.time() - t_run, 1)
    write_summary(tests, cdf, wdf, pm, ov, fpt, F0_LIST)
    (OUT_DIR / 'tests.json').write_text(
        json.dumps(tests, indent=1, default=str), encoding='utf-8')
    log(f"done in {tests['runtime_s']:.0f}s "
        f"({tests['runtime_s'] / 3600.0:.2f} h)")
    return 0


def _dry_run_report(data, tests, run_meta):
    log('')
    log('=' * 78)
    log('DRY RUN REPORT')
    log('=' * 78)
    g = tests['guard1']
    log(f"guard 1: {g['g097_1']['n_windows']} windows, max |cov - cached| "
        f"{g['g097_1']['max_abs_cov_diff']:.3e}, "
        f"{g['g097_1']['meta_mismatches']} metadata mismatches, cached "
        f"samples vs rebuild {g['cache_max_dev']:.3e}, PROMPT 097 guard 2 "
        f"trace {g['g097_2_worst_trace']:.3e} / eigenvalue "
        f"{g['g097_2_min_eig']:.3e}, guard 3 p_E {g['g097_3_on']:.6f} at "
        f"10 Hz -> {'PASS' if g['ok'] else 'FAIL'}")
    g = tests['guard2']
    log('guard 2: ' + '; '.join(
        f"{k} trace {v['trace_err']:.2e} eig {v['min_eig']:.2e}"
        for k, v in g['per_step'].items())
        + f" -> {'PASS' if g['ok'] else 'FAIL'}")
    log('guard 3: run on the full cohort only (it compares every patient '
        'mean against PROMPT 097)')
    g = tests['guard4']
    log(f"guard 4: worst |four-qubit - product| {g['worst_abs_diff']:.3e}, "
        f"worst joint {g['worst_abs_joint']:.3e}, float32 path "
        f"{g['worst_abs_diff_float32']:.3e} "
        f"-> {'PASS' if g['ok'] else 'FAIL'}")
    g = tests['guard5']
    log(f"guard 5: ratio to the spec 2 +/- "
        f"{g['worst_ratio_dev_from_2']:.2e}, worst relative after the "
        f"factor 2 {g['worst_rel_after_factor2']:.3e}, {g['n_failed']} "
        f"failures -> {'PASS' if g['ok'] else 'FAIL'}")
    g = tests['guard6']
    log(f"guard 6: worst deviation from the architect's values "
        f"{g['worst_abs_dev']:.4f} (tol {G6_TOL:g}), lead signs agree "
        f"{g['signs_ok']} -> {'PASS' if g['ok'] else 'FAIL'}")
    for c in CONDITIONS:
        d = g['per_condition'][c]
        log('  ' + c + ': ' + ' '.join(
            f"{k} {d['got'][k]:+.4f} (ref {G6_REF[c][k]:+.3f})"
            for k in G6_KEYS))
    p = run_meta['projection']
    log('')
    log(f"projected full runtime: {p['core_seconds_per_window']:.2f} core-s "
        f"per window measured on {p['n_windows_measured']} windows -> "
        f"{p['projected_hours']:.2f} h for {p['n_windows_total']} windows on "
        f"{p['n_workers']} workers (bar {COST_RULE_HOURS:g} h, so the full "
        f"run will use "
        + ('the reduced window set)' if p['projected_hours']
           > COST_RULE_HOURS else 'all windows)'))
    log(f"  simulation {run_meta['seconds']:.0f}s wall, slowest block "
        f"{run_meta['slowest_block']:.1f}s")
    log('')
    subject = sorted(data)[0]
    d = data[subject]
    fi = F0_LIST.index(10.0)
    pi = PAIRS.index((0, 1))
    rows = (list(np.where(d['kind'] == p2.KIND_INTER)[0][:3])
            + list(np.where(d['kind'] == p2.KIND_ICTAL)[0][:3]))
    log(f'{subject}, channels 1 and 2, f0 = 10 Hz, theta = g = 0.2:')
    log(f"{'kind':11s} {'win':>4s} {'start':>8s} {'cond':>5s}  "
        + ' '.join(f'{READING_LABEL[r]:>9s}' for r in READINGS))
    for i in rows:
        for ci, cond in enumerate(CONDITIONS):
            v = d['pair'][i, pi, fi, ci]
            kn = KIND_NAME[int(d['kind'][i])]
            log(f"{kn:11s} {int(d['win_index'][i]):4d} "
                f"{d['start'][i]:8.1f} {cond:>5s}  "
                + ' '.join(f'{x:+9.5f}' for x in v))
    log('')
    log(f"worst trace error over the dry run "
        f"{run_meta['worst_trace_err']:.3e}, smallest sampled eigenvalue "
        f"{run_meta['min_eig']:.3e}")
    log('=' * 78)


if __name__ == '__main__':
    raise SystemExit(main())
