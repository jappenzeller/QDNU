#!/usr/bin/env python3
"""
================================================================================
PROMPT 098 - Fed E/I unit: wiring at matched level, then the classical twin
================================================================================

Two parts, run in order. Part 1 repeats PROMPT 097's Method A against Method B
comparison with each method given its own pump size, set with the couplings
on, so that both sit at the same excitatory level. Part 2 asks how much of the
unfitted separation a classical band-power measure already gives, and what
saturation and the E/I loop each add on top of it. The unit, its window cache,
its guards and its calibration helper are imported from PROMPT 097 and not
re-implemented. This closes the fed-unit line: no stage 2 follows.

--------------------------------------------------------------------------------
EXPECTATION BLOCK  (written into this script before it was run)
--------------------------------------------------------------------------------

    Jim (2026-11-27), on PROMPT 097's reversed result: "the reversed result
    makes sense once i think about it some more, check the wiring difference
    first, then check the classical twin, then stop, don't want to get off
    track too far"

    Part 1 as a prediction: the PROMPT 097 direction holds, Method A is
    steadier than Method B, when both sit at the same excitatory level.
    Part 2: Jim stated no expectation.

--------------------------------------------------------------------------------
PRE-DECLARED  (written into this script before it was run)
--------------------------------------------------------------------------------

    Pre-declared, M1. Relative swing of p_E, A minus B, per-patient mean over
    interictal windows and channels, paired over the 22 patients, at the
    primary cell, at each of the four frequencies: mean difference, 95 %
    bootstrap CI (2000 resamples, rng 42), Wilcoxon exact with Pratt,
    rank-biserial. Verdict per frequency as in 097. Overall HOLDS if B is less
    stable at three or four frequencies (the 097 direction), REVERSES if A is
    less stable at three or four, otherwise MIXED.

    Pre-declared, T1 (architect's criterion; Jim stated no expectation). The
    full unit beats its classical twin: rung 2A minus rung 0 on the 32-feature
    readout, mean raw AUC, 95 % CI of the paired difference excluding zero.
    PASS if above zero, REVERSED if below, otherwise NO DIFFERENCE. The four
    scalar-score comparisons are reported beside it with Holm-adjusted p.

--------------------------------------------------------------------------------
PART 1 - WIRING DIFFERENCE AT MATCHED LEVEL
--------------------------------------------------------------------------------

Unit, leak, frequencies and burn-in exactly as PROMPT 097, by import. Two
coupling cells: the primary cell theta = 0.2, g = 0.2 and the cell where the
sign flipped in 097, theta = 0.4, g = 0.2. For each method, frequency and cell
eta is found by bisection so that the mean p_E over all interictal windows and
all 8 channels, after burn-in, is 0.150 +/- 0.003 - eight eta values per cell,
sixteen in all. All windows are then run with those values and, per window and
channel, these are recorded: mean p_E, mean p_I, relative swing of p_E, lag of
p_I behind p_E (097's convention) and the time for the autocorrelation of p_E
to fall to 1/e.

--------------------------------------------------------------------------------
PART 2 - THE CLASSICAL TWIN
--------------------------------------------------------------------------------

Four rungs, each one number per window, channel and frequency:

    rung 0   linear band power through the unit's own filter   reference
    rung 1   one leaking qubit, couplings off (theta = g = 0)  saturation
    rung 2A  full unit, Method A, primary cell                 + E/I loop
    rung 2B  full unit, Method B, primary cell                 + E/I loop

Rung 0, exactly: with phi_n and gamma as in PROMPT 097,

    a_n = sqrt(1 - gamma) (a_{n-1} + x_n e^{-i phi_n}),    a_{-1} = 0

and the rung-0 value is the mean of |a_n|^2 after burn-in. The leak multiplies
after the input is added, matching the unit's pump-then-leak order. Rungs 1, 2A
and 2B use the mean p_E after burn-in with PROMPT 097's calibrated eta (the
uncoupled calibration), so rungs 2A and 2B reproduce 097's numbers.

Scoring: strict labelling primary, preictal-inclusive secondary,
select_windows, seeds 0-9, nothing left to fit for the scalar scores. The
scalar score is the rung's value averaged over the 8 channels, one per
frequency, scored by per-patient AUC raw and oracle. The 32-feature readout
takes the rung's values for 8 channels x 4 frequencies as 32 log-transformed
features through shrinkage LDA, leave-one-patient-out, the run_fold_lda
protocol; the P2REV-02 tangent-space bar (0.774 over 10 seeds) is printed
beside it. Paired tests over the 22 patients on seed-averaged AUCs for rung 1
minus rung 0, rung 2A minus rung 1, rung 2B minus rung 1 and rung 2A minus
rung 0.

--------------------------------------------------------------------------------
GUARDS
--------------------------------------------------------------------------------

    1. PROMPT 097's guards 1, 2 and 3, by import.
    2. Rung 2 reproduces 097: mean p_E per patient, method and frequency at
       the primary cell equals results/prompt097/patient_means.csv.gz to
       1e-9.
    3. Rung 0 is the small-pump limit: on 50 windows, with eta = 1e-3 and the
       couplings off, mean p_E divided by (eta/2)^2 equals the rung-0 value to
       within 1 % relative.
    4. Matching reached (Part 1): the eight eta values per cell and the mean
       coupled p_E each produced.

Everything is seeded from zlib.crc32; hash() is never used. BLAS is pinned to
one thread per worker. results/prompt097 is read, never written.

Usage:
    python scripts/prompt098_matched_and_twin.py [--subjects chb01,...]
        [--dry-run] [--jobs N] [--skip-rungs] [--skip-match] [--skip-part1]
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

import p2rev02_classical_rerun as p2            # noqa: E402
import prompt095_phase_pairing as p95           # noqa: E402
import prompt097_fed_ei_unit as u               # noqa: E402
from sagemaker.train_full_cohort import QUANTUM_CHANNELS   # noqa: E402

OUT_DIR = PROJECT_ROOT / 'results' / 'prompt098'
CACHE_DIR = OUT_DIR / 'cache'
P1_SHARD_DIR = CACHE_DIR / 'part1_shards'
RUNG_SHARD_DIR = CACHE_DIR / 'rung_shards'
FIG_DIR = OUT_DIR / 'figures'
P097_DIR = PROJECT_ROOT / 'results' / 'prompt097'

# ---- imported from PROMPT 097, not redefined -------------------------------
N_CH = u.N_CH
GAMMA = u.GAMMA
F0_LIST = list(u.F0_LIST)
PRIMARY_CELL = u.PRIMARY_CELL
BURN_IN_SEC = u.BURN_IN_SEC
WIN_CHUNK = u.WIN_CHUNK
KIND_NAME = u.KIND_NAME

FLIP_CELL = (0.4, 0.2)            # where the sign flipped in PROMPT 097
M1_CELLS = [PRIMARY_CELL, FLIP_CELL]
METHODS = ('A', 'B')

MATCH_TARGET = 0.150
MATCH_TOL = 0.003
MATCH_STEP = 1.25                 # geometric bracketing step on eta
MATCH_MAX_EXPAND = 10
MATCH_MAX_ROUNDS = 40

PART1_QUANTITIES = ['mean_pE', 'mean_pI', 'rel_swing', 'lag_ms', 'ac_time_ms']

RUNGS = ['0', '1', '2A', '2B']
RUNG_LABEL = {'0': 'linear band power through the unit filter',
              '1': 'one leaking qubit, couplings off',
              '2A': 'full unit, Method A, primary cell',
              '2B': 'full unit, Method B, primary cell'}
COMPARISONS = [('rung 1 - rung 0', '1', '0'),
               ('rung 2A - rung 1', '2A', '1'),
               ('rung 2B - rung 1', '2B', '1'),
               ('rung 2A - rung 0', '2A', '0')]
T1_COMPARISON = 'rung 2A - rung 0'
LABELLINGS = ['strict', 'original']      # strict primary, preictal-inclusive
SEEDS = list(range(10))
P2REV02_LDA_BAR = 0.774
AC_LEVEL = float(np.exp(-1.0))
LOG_FLOOR = 1e-30

G2_TOL = 1e-9
G2_REF_DECIMALS = 8               # patient_means.csv.gz is stored rounded
G3_ETA = 1e-3
G3_N_WINDOWS = 50
G3_REL_TOL = 0.01


def log(msg=''):
    print(f'{datetime.now():%H:%M:%S} | {msg}', flush=True)


def crc_seed(*parts) -> int:
    return p95.crc_seed(*parts)


# =============================================================================
# RUNG 0 - the classical twin of the pump
# =============================================================================

def rung0_values(x: np.ndarray, lengths: np.ndarray, fs: int, f0: float,
                 gamma: float, burn: int) -> np.ndarray:
    """Mean |a_n|^2 after burn-in for the recursion written in the docstring.

    a_n = sqrt(1 - gamma) (a_{n-1} + x_n e^{-i phi_n}), a_{-1} = 0, with the
    leak applied after the input is added. Vectorised over rows; each row
    contributes only its own real samples.
    """
    B, T = x.shape
    L = np.asarray(lengths, int)
    dec = np.sqrt(1.0 - float(gamma))
    phase = np.exp(-2j * np.pi * float(f0) * np.arange(T) / float(fs))
    a = np.zeros(B, np.complex128)
    tot = np.zeros(B, np.float64)
    cnt = np.zeros(B, np.int64)
    for t in range(T):
        a = dec * (a + x[:, t].astype(np.float64) * phase[t])
        if t >= burn:
            m = L > t
            if not m.any():
                break
            tot[m] += a[m].real ** 2 + a[m].imag ** 2
            cnt[m] += 1
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


# =============================================================================
# AUTOCORRELATION TIME OF p_E
# =============================================================================

def autocorr_time_ms(pE: np.ndarray, lengths: np.ndarray, fs: int,
                     burn: int):
    """Time in ms for the autocorrelation of p_E to fall to 1/e.

    The post-burn-in series is mean-removed, its biased autocorrelation is
    taken by FFT and normalised to 1 at lag 0, and the first lag at which it
    drops below 1/e is found, linearly interpolated between that lag and the
    one before. Rows whose autocorrelation never reaches 1/e inside the window
    get the longest lag available and are counted separately.
    """
    from scipy.fft import irfft, next_fast_len, rfft
    B = pE.shape[0]
    out = np.full(B, np.nan)
    reached = np.zeros(B, bool)
    scored = np.zeros(B, bool)
    for Lv in np.unique(lengths):
        Lv = int(Lv)
        rows = np.where(lengths == Lv)[0]
        n = Lv - burn
        if n < 4:
            continue
        a = pE[rows, burn:Lv].astype(np.float64)
        a = a - a.mean(1, keepdims=True)
        nfft = next_fast_len(2 * n)
        F = rfft(a, nfft, axis=1)
        ac = irfft(F * np.conj(F), nfft, axis=1)[:, :n]
        z = ac[:, 0]
        good = z > 0
        if not good.any():
            continue
        r = ac[good] / z[good][:, None]
        below = r < AC_LEVEL
        below[:, 0] = False
        has = below.any(1)
        k = np.argmax(below, axis=1)
        t = np.full(r.shape[0], float(n - 1))
        kk = k[has]
        r0 = r[has, kk - 1]
        r1 = r[has, kk]
        frac = np.where(r0 > r1, (r0 - AC_LEVEL) / (r0 - r1), 0.0)
        t[has] = kk - 1 + frac
        gr = rows[good]
        out[gr] = t / float(fs) * 1e3
        scored[gr] = True
        reached[gr[has]] = True
    return out, reached, scored


def part1_stats(pE, pI, lengths, fs, burn):
    """The five Part 1 quantities for a batch of (window, channel) series."""
    st = u.series_stats(pE, pI, lengths, fs, burn)
    ac, reached, scored = autocorr_time_ms(pE, lengths, fs, burn)
    out = {q: st[q] for q in PART1_QUANTITIES if q in st}
    out['ac_time_ms'] = ac
    return out, int(reached.sum()), int(scored.sum())


# =============================================================================
# GUARD 1 - PROMPT 097's guards 1, 2 and 3, by import
# =============================================================================

def guard1_subject(subject: str):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _guard1_subject(subject)


def _guard1_subject(subject: str):
    """PROMPT 095's rebuild and guard 1 tally, run without writing anything,
    plus a check that PROMPT 097's cached samples equal the rebuild exactly."""
    tally = p95.new_guard1_tally()
    meta = u.load_meta(subject)
    X = u.load_x(subject, mmap=True)
    cached_lengths = np.asarray(meta['length'], int)
    dev = 0.0
    pad = 0.0
    n_len_mismatch = 0
    i = 0
    for w in p95.iter_windows(subject, tally):
        xf = w['x'].astype(np.float32)
        if i < X.shape[0]:
            L = int(xf.shape[1])
            if int(cached_lengths[i]) != L:
                n_len_mismatch += 1
            else:
                dev = max(dev, float(np.max(np.abs(X[i, :, :L] - xf))))
                if X.shape[2] > L:
                    pad = max(pad, float(np.max(np.abs(X[i, :, L:]))))
        i += 1
    return dict(subject=subject, guard1=p95.guard1_summary(tally),
                n_windows=int(i), n_cached=int(X.shape[0]),
                cache_max_dev=dev, cache_pad_max=pad,
                length_mismatches=int(n_len_mismatch))


# =============================================================================
# GUARD 3 - rung 0 is the small-pump limit
# =============================================================================

def guard_small_pump(subject: str) -> dict:
    """With eta = 1e-3 and the couplings off, mean p_E / (eta/2)^2 must equal
    the rung-0 value to within 1 % relative, on 50 windows."""
    meta = u.load_meta(subject)
    n = int(min(G3_N_WINDOWS, len(meta['length'])))
    X = np.asarray(u.load_x(subject, mmap=True)[:n])
    fs = int(meta['fs'][0])
    burn = int(round(BURN_IN_SEC * fs))
    x, lengths = u.flatten_rows(X, meta['length'][:n])
    per_f0 = {}
    worst = 0.0
    for f0 in F0_LIST:
        r0 = rung0_values(x, lengths, fs, f0, GAMMA, burn)
        r = u.simulate(x, lengths, fs, G3_ETA, f0, 0.0, 0.0, GAMMA, 'B',
                       eig_every=10 ** 9)
        pe = u.series_stats(r['pE'], r['pI'], lengths, fs, burn)['mean_pE']
        scaled = pe / (G3_ETA / 2.0) ** 2
        ok = np.isfinite(r0) & np.isfinite(scaled) & (r0 > 0)
        rel = np.abs(scaled[ok] - r0[ok]) / r0[ok]
        agg = abs(float(scaled[ok].mean() - r0[ok].mean())
                  / float(r0[ok].mean()))
        per_f0[f0] = dict(mean_rung0=float(r0[ok].mean()),
                          mean_pE_scaled=float(scaled[ok].mean()),
                          rel_diff_of_means=agg,
                          max_rel_diff_per_series=float(rel.max()),
                          n_series=int(ok.sum()))
        worst = max(worst, agg)
    return dict(subject=subject, n_windows=n, n_series=int(x.shape[0]),
                eta=G3_ETA, rel_tol=G3_REL_TOL, per_f0=per_f0,
                worst_rel_diff_of_means=worst, ok=bool(worst < G3_REL_TOL))


# =============================================================================
# GUARD 4 / PART 1 - matched calibration with the couplings on
# =============================================================================

def match_block(args):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _match_block(args)


def _match_block(args):
    """Sum of mean p_E over a slice of one patient's interictal windows and
    the 8 channels, with the couplings on, for each (f0, eta, method,
    theta, g) asked for."""
    subject, lo, hi, reqs = args
    meta = u.load_meta(subject)
    sel = np.where(meta['kind'] == p2.KIND_INTER)[0][lo:hi]
    out = {}
    if len(sel) == 0:
        return subject, out
    X = np.asarray(u.load_x(subject, mmap=True)[sel])
    fs = int(meta['fs'][0])
    burn = int(round(BURN_IN_SEC * fs))
    x, lengths = u.flatten_rows(X, meta['length'][sel])
    pE = np.empty(x.shape, np.float32)
    pI = np.empty_like(pE)
    for (f0, eta, method, th, gg) in reqs:
        tot, cnt = 0.0, 0
        for s in range(0, x.shape[0], WIN_CHUNK * N_CH):
            xb = x[s:s + WIN_CHUNK * N_CH]
            lb = lengths[s:s + WIN_CHUNK * N_CH]
            r = u.simulate(xb, lb, fs, eta, f0, th, gg, GAMMA, method,
                           pE=pE[s:s + WIN_CHUNK * N_CH],
                           pI=pI[s:s + WIN_CHUNK * N_CH],
                           eig_every=10 ** 9)
            st = u.series_stats(r['pE'], r['pI'], lb, fs, burn)
            v = st['mean_pE']
            tot += float(np.nansum(v))
            cnt += int(np.sum(np.isfinite(v)))
        out[(f0, eta, method, th, gg)] = (tot, cnt)
    return subject, out


def match_jobs(subjects, jobs_wanted):
    """One job per patient for the full cohort; with fewer patients than
    workers, each patient's interictal windows are split so that the cores are
    used. Only the calibration is split this way."""
    n_inter = {}
    for s in subjects:
        meta = u.load_meta(s)
        n_inter[s] = int((meta['kind'] == p2.KIND_INTER).sum())
    per = max(1, int(np.ceil(jobs_wanted / max(1, len(subjects)))))
    out = []
    for s in subjects:
        n = n_inter[s]
        if per <= 1 or n == 0:
            out.append((s, 0, n))
            continue
        edges = np.linspace(0, n, per + 1).round().astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            if b > a:
                out.append((s, int(a), int(b)))
    return out


def match_calibrate(subjects, parallel, cells, eta0, jobs_wanted,
                    verbose=True) -> dict:
    """One eta per (method, cell, frequency) by bisection on the mean coupled
    p_E over all interictal windows and all 8 channels.

    Every key advances in lockstep so that one round of parallel work covers
    all of them. The bracket is found by stepping geometrically from PROMPT
    097's uncoupled eta, then the interval is halved until the mean is inside
    MATCH_TARGET +/- MATCH_TOL.
    """
    blocks = match_jobs(subjects, jobs_wanted)
    keys = [(m, th, gg, f0) for (th, gg) in cells for m in METHODS
            for f0 in F0_LIST]

    def evaluate(pairs):
        reqs = sorted({(k[3], float(e), k[0], k[1], k[2]) for k, e in pairs})
        res = parallel(match_block, [(s, lo, hi, reqs)
                                     for (s, lo, hi) in blocks])
        acc = {j: [0.0, 0] for j in reqs}
        for _, out in res:
            for j, (tot, cnt) in out.items():
                acc[j][0] += tot
                acc[j][1] += cnt
        got = {}
        for k, e in pairs:
            j = (k[3], float(e), k[0], k[1], k[2])
            tot, cnt = acc[j]
            got[(k, float(e))] = (tot / cnt) if cnt else np.nan
        return got

    state = {k: dict(lo=None, hi=None, eta=None, mean=None, rounds=0,
                     trace=[], n_eval=0) for k in keys}

    def absorb(k, eta, mean, stage):
        st = state[k]
        st['trace'].append(dict(eta=float(eta), mean=float(mean),
                                stage=stage))
        st['n_eval'] += 1
        if st['eta'] is None and abs(mean - MATCH_TARGET) <= MATCH_TOL:
            st.update(eta=float(eta), mean=float(mean))
        if mean < MATCH_TARGET:
            if st['lo'] is None or eta > st['lo']:
                st['lo'] = float(eta)
        else:
            if st['hi'] is None or eta < st['hi']:
                st['hi'] = float(eta)

    def bracketed(k):
        st = state[k]
        return st['lo'] is not None and st['hi'] is not None

    # ---- probe at PROMPT 097's uncoupled eta ------------------------------
    pairs = [(k, eta0[k[3]]) for k in keys]
    for (k, e), m in evaluate(pairs).items():
        absorb(k, e, float(m), 'probe')
    if verbose:
        for k in keys:
            st = state[k]
            log(f'  probe {k[0]} theta={k[1]:g} g={k[2]:g} '
                f'f0={k[3]:g} Hz: eta={eta0[k[3]]:.6f} -> '
                f"{st['trace'][0]['mean']:.4f}")

    # ---- step geometrically until bracketed ------------------------------
    for _ in range(MATCH_MAX_EXPAND):
        pairs = []
        for k in keys:
            st = state[k]
            if st['eta'] is not None or bracketed(k):
                continue
            if st['hi'] is None:
                pairs.append((k, st['lo'] * MATCH_STEP))
            else:
                pairs.append((k, st['hi'] / MATCH_STEP))
        if not pairs:
            break
        for (k, e), m in evaluate(pairs).items():
            absorb(k, e, float(m), 'expand')
        if verbose:
            log('  expanded: ' + ' '.join(
                f'{k[0]}/{k[3]:g}Hz/t{k[1]:g} eta={e:.4f}->'
                f"{state[k]['trace'][-1]['mean']:.4f}" for k, e in pairs))

    # ---- bisect -----------------------------------------------------------
    rounds = 0
    while rounds < MATCH_MAX_ROUNDS:
        pairs = []
        for k in keys:
            st = state[k]
            if st['eta'] is None and bracketed(k):
                pairs.append((k, 0.5 * (st['lo'] + st['hi'])))
        if not pairs:
            break
        rounds += 1
        got = evaluate(pairs)
        for (k, e), m in got.items():
            state[k]['rounds'] += 1
            absorb(k, e, float(m), 'bisection')
        if verbose:
            left = sum(1 for k in keys if state[k]['eta'] is None)
            log(f'  bisection round {rounds}: {len(pairs)} evaluated, '
                f'{left} still open')
    etas = {k: state[k]['eta'] for k in keys}
    return dict(
        eta={'|'.join((k[0], f'{k[1]:g}', f'{k[2]:g}', f'{k[3]:g}')):
             state[k]['eta'] for k in keys},
        mean_pE={'|'.join((k[0], f'{k[1]:g}', f'{k[2]:g}', f'{k[3]:g}')):
                 state[k]['mean'] for k in keys},
        rounds={'|'.join((k[0], f'{k[1]:g}', f'{k[2]:g}', f'{k[3]:g}')):
                state[k]['rounds'] for k in keys},
        n_eval={'|'.join((k[0], f'{k[1]:g}', f'{k[2]:g}', f'{k[3]:g}')):
                state[k]['n_eval'] for k in keys},
        trace={'|'.join((k[0], f'{k[1]:g}', f'{k[2]:g}', f'{k[3]:g}')):
               state[k]['trace'] for k in keys},
        target=MATCH_TARGET, tol=MATCH_TOL, step=MATCH_STEP,
        n_subjects=len(subjects), n_blocks=len(blocks),
        cells=[list(c) for c in cells],
        total_evaluations=int(sum(state[k]['n_eval'] for k in keys)),
        ok=bool(all(v is not None for v in etas.values())),
        _etas=etas)


def eta_key(method, th, gg, f0):
    return '|'.join((method, f'{th:g}', f'{gg:g}', f'{f0:g}'))


# =============================================================================
# PER-ROW SHARDS  (written to the untracked cache for auditing)
# =============================================================================

def row_prefix(subject, files, starts, kinds, s0, s1):
    return [f'{subject},{files[i]},{starts[i]:g},{KIND_NAME[kinds[i]]},'
            f'{c + 1},' for i in range(s0, s1) for c in range(N_CH)]


def write_rows(fh, prefix, tail, cols):
    for p, vals in zip(prefix, zip(*cols)):
        fh.write(p + tail + ','.join(
            '' if not np.isfinite(v) else f'{v:.6g}' for v in vals) + '\n')
    return len(prefix)


def concat_shards(shard_dir, subjects, path, header):
    with gzip.open(path, 'wt', newline='') as out:
        out.write(header)
        for s in subjects:
            p = shard_dir / f'{s}.csv.gz'
            if not p.exists():
                continue
            with gzip.open(p, 'rt') as fh:
                while True:
                    buf = fh.read(1 << 22)
                    if not buf:
                        break
                    out.write(buf)
    return path.stat().st_size


# =============================================================================
# PART 1 - the matched run  (one worker call = one patient)
# =============================================================================

def part1_subject(args):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _part1_subject(args)


def _part1_subject(args):
    """Every (window, channel, f0, method, cell) of one patient at the matched
    eta values, aggregated per (f0, method, cell, kind) over that patient's
    windows and channels."""
    subject, etas, cells, f0_list, shard = args
    t0 = time.time()
    meta = u.load_meta(subject)
    X = np.asarray(u.load_x(subject, mmap=False))
    n_win = X.shape[0]
    fs = int(meta['fs'][0])
    burn = int(round(BURN_IN_SEC * fs))
    kinds = meta['kind'].astype(int)
    files = meta['src_file']
    starts = meta['start'].astype(float)
    agg = {}
    ac_reached, ac_scored, n_rows = 0, 0, 0
    worst_trace = 0.0
    if shard:
        P1_SHARD_DIR.mkdir(parents=True, exist_ok=True)
    fh = (gzip.open(P1_SHARD_DIR / f'{subject}.csv.gz', 'wt', newline='')
          if shard else None)
    try:
        for s0 in range(0, n_win, WIN_CHUNK):
            s1 = min(n_win, s0 + WIN_CHUNK)
            x, lengths = u.flatten_rows(X[s0:s1], meta['length'][s0:s1])
            row_kind = np.repeat(kinds[s0:s1], N_CH)
            prefix = row_prefix(subject, files, starts, kinds, s0, s1)
            pE = np.empty(x.shape, np.float32)
            pI = np.empty_like(pE)
            for f0 in f0_list:
                for method in METHODS:
                    for (th, gg) in cells:
                        eta = etas[eta_key(method, th, gg, f0)]
                        r = u.simulate(x, lengths, fs, eta, f0, th, gg, GAMMA,
                                       method, pE=pE, pI=pI,
                                       eig_every=10 ** 9)
                        worst_trace = max(worst_trace, r['max_trace_err'])
                        st, nr, ns = part1_stats(pE, pI, lengths, fs, burn)
                        ac_reached += nr
                        ac_scored += ns
                        cols = [st[q] for q in PART1_QUANTITIES]
                        vals = np.column_stack(cols)
                        if fh is not None:
                            n_rows += write_rows(
                                fh, prefix,
                                f'{f0:g},{method},{th:g},{gg:g},', cols)
                        for kd in np.unique(row_kind):
                            m = row_kind == kd
                            key = (f0, method, th, gg, int(kd))
                            if key not in agg:
                                agg[key] = [np.zeros(len(PART1_QUANTITIES)),
                                            np.zeros(len(PART1_QUANTITIES))]
                            v = vals[m]
                            good = np.isfinite(v)
                            agg[key][0] += np.where(good, v, 0.0).sum(0)
                            agg[key][1] += good.sum(0)
    finally:
        if fh is not None:
            fh.close()
    return dict(subject=subject, agg=agg, kind=kinds, n_rows=n_rows,
                ac_reached=ac_reached, ac_scored=ac_scored,
                worst_trace_err=worst_trace, seconds=time.time() - t0)


# =============================================================================
# PART 2 - the four rungs  (one worker call = one patient)
# =============================================================================

def rung_subject(args):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _rung_subject(args)


def _rung_subject(args):
    """Rung 0, 1, 2A and 2B for every (window, channel, f0) of one patient.

    The chunking, the statistics and the per-kind accumulation of rungs 2A and
    2B follow PROMPT 097's run exactly so that guard 2 can compare the patient
    means bit for bit.
    """
    subject, eta0, f0_list, shard = args
    t0 = time.time()
    meta = u.load_meta(subject)
    X = np.asarray(u.load_x(subject, mmap=False))
    n_win = X.shape[0]
    fs = int(meta['fs'][0])
    burn = int(round(BURN_IN_SEC * fs))
    kinds = meta['kind'].astype(int)
    files = meta['src_file']
    starts = meta['start'].astype(float)
    th, gg = PRIMARY_CELL
    vals = {(rg, f0): np.full((n_win, N_CH), np.nan)
            for rg in RUNGS for f0 in f0_list}
    agg = {}
    worst_trace = 0.0
    n_rows = 0
    if shard:
        RUNG_SHARD_DIR.mkdir(parents=True, exist_ok=True)
    fh = (gzip.open(RUNG_SHARD_DIR / f'{subject}.csv.gz', 'wt', newline='')
          if shard else None)
    try:
        for s0 in range(0, n_win, WIN_CHUNK):
            s1 = min(n_win, s0 + WIN_CHUNK)
            nb = s1 - s0
            x, lengths = u.flatten_rows(X[s0:s1], meta['length'][s0:s1])
            row_kind = np.repeat(kinds[s0:s1], N_CH)
            prefix = row_prefix(subject, files, starts, kinds, s0, s1)
            pE = np.empty(x.shape, np.float32)
            pI = np.empty_like(pE)
            for f0 in f0_list:
                eta = eta0[f0]
                v0 = rung0_values(x, lengths, fs, f0, GAMMA, burn)
                vals[('0', f0)][s0:s1] = v0.reshape(nb, N_CH)
                if fh is not None:
                    n_rows += write_rows(fh, prefix, f'{f0:g},0,', [v0])
                r = u.simulate(x, lengths, fs, eta, f0, 0.0, 0.0, GAMMA, 'B',
                               pE=pE, pI=pI, eig_every=10 ** 9)
                worst_trace = max(worst_trace, r['max_trace_err'])
                st1 = u.series_stats(pE, pI, lengths, fs, burn)
                vals[('1', f0)][s0:s1] = st1['mean_pE'].reshape(nb, N_CH)
                if fh is not None:
                    n_rows += write_rows(fh, prefix, f'{f0:g},1,',
                                         [st1['mean_pE']])
                for method in METHODS:
                    r = u.simulate(x, lengths, fs, eta, f0, th, gg, GAMMA,
                                   method, pE=pE, pI=pI, eig_every=10 ** 9)
                    worst_trace = max(worst_trace, r['max_trace_err'])
                    st = u.series_stats(pE, pI, lengths, fs, burn)
                    st['final_pE'] = r['final_pE']
                    st['final_pI'] = r['final_pI']
                    st['final_ZZ'] = r['final_ZZ']
                    cols = [st[k] for k in u.STAT_NAMES]
                    v13 = np.column_stack(
                        cols + [st['frac_ceiling'] + st['frac_floor']])
                    for kd in np.unique(row_kind):
                        m = row_kind == kd
                        key = (f0, method, int(kd))
                        if key not in agg:
                            agg[key] = [0.0, 0]
                        vv = v13[m]
                        good = np.isfinite(vv)
                        agg[key][0] += np.where(good, vv, 0.0).sum(0)[0]
                        agg[key][1] += int(good[:, 0].sum())
                    rg = '2A' if method == 'A' else '2B'
                    vals[(rg, f0)][s0:s1] = st['mean_pE'].reshape(nb, N_CH)
                    if fh is not None:
                        n_rows += write_rows(fh, prefix, f'{f0:g},{rg},',
                                             [st['mean_pE']])
    finally:
        if fh is not None:
            fh.close()
    return dict(subject=subject, vals=vals, agg=agg, kind=kinds,
                n_rows=n_rows, worst_trace_err=worst_trace,
                seconds=time.time() - t0)


# =============================================================================
# GUARD 2 - rung 2 reproduces PROMPT 097
# =============================================================================

def guard_reproduce_097(results, f0_list) -> dict:
    """Mean p_E per patient, method and frequency at the primary cell against
    results/prompt097/patient_means.csv.gz.

    That table is stored rounded to 8 decimals, so the recomputation is
    rounded the same way before differencing; the unrounded difference is
    reported beside it.
    """
    import pandas as pd
    ref_path = P097_DIR / 'patient_means.csv.gz'
    if not ref_path.exists():
        return dict(ok=False, reason=f'{ref_path} is missing')
    ref = pd.read_csv(ref_path)
    ref = ref[(ref['quantity'] == 'mean_pE')
              & (np.isclose(ref['theta'], PRIMARY_CELL[0]))
              & (np.isclose(ref['g'], PRIMARY_CELL[1]))]
    rows = []
    for res in results:
        for (f0, method, kd), (tot, cnt) in res['agg'].items():
            if cnt <= 0:
                continue
            rows.append(dict(patient=res['subject'], f0=float(f0),
                             method=method, kind=KIND_NAME[kd],
                             mean_new=tot / cnt, n_new=int(cnt)))
    new = pd.DataFrame(rows)
    mrg = new.merge(ref[['patient', 'f0', 'method', 'kind', 'mean', 'n']]
                    .rename(columns={'mean': 'mean_ref', 'n': 'n_ref'}),
                    on=['patient', 'f0', 'method', 'kind'], how='left')
    matched = mrg[mrg['mean_ref'].notna()]
    d_round = np.abs(np.round(matched['mean_new'].to_numpy(float),
                              G2_REF_DECIMALS)
                     - matched['mean_ref'].to_numpy(float))
    d_raw = np.abs(matched['mean_new'].to_numpy(float)
                   - matched['mean_ref'].to_numpy(float))
    n_count = int((matched['n_new'].to_numpy(int)
                   != matched['n_ref'].to_numpy(int)).sum())
    worst = matched.iloc[int(np.argmax(d_round))] if len(matched) else None
    return dict(
        n_compared=int(len(matched)), n_unmatched=int(len(mrg) - len(matched)),
        n_reference_rows=int(len(ref)), reference=str(ref_path.name),
        reference_decimals=G2_REF_DECIMALS, tol=G2_TOL,
        max_abs_diff_rounded=float(d_round.max()) if len(matched) else None,
        max_abs_diff_raw=float(d_raw.max()) if len(matched) else None,
        n_window_count_mismatches=n_count,
        worst_row=(None if worst is None else
                   dict(patient=str(worst['patient']), f0=float(worst['f0']),
                        method=str(worst['method']), kind=str(worst['kind']),
                        recomputed=float(worst['mean_new']),
                        reference=float(worst['mean_ref']))),
        ok=bool(len(matched) > 0 and n_count == 0
                and len(mrg) == len(matched)
                and float(d_round.max()) < G2_TOL))


# =============================================================================
# PART 1 ANALYSIS
# =============================================================================

def part1_frame(results):
    import pandas as pd
    rows = []
    for res in results:
        for (f0, method, th, gg, kd), (tot, cnt) in res['agg'].items():
            for j, name in enumerate(PART1_QUANTITIES):
                if cnt[j] > 0:
                    rows.append(dict(patient=res['subject'], f0=float(f0),
                                     method=method, theta=th, g=gg,
                                     kind=KIND_NAME[kd], quantity=name,
                                     mean=tot[j] / cnt[j], n=int(cnt[j])))
    return pd.DataFrame(rows)


def paired_ab(adf, quantity, kind, cells, f0_list):
    """A minus B, paired over patients, per (cell, frequency)."""
    import pandas as pd
    sub = adf[(adf['quantity'] == quantity) & (adf['kind'] == kind)]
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
                quantity=quantity, kind=kind, cell=f'theta={th:g},g={gg:g}',
                theta=th, g=gg, f0=f0,
                mean_A=float(a.mean()), mean_B=float(b.mean()),
                mean_diff=float((a - b).mean()), ci_lo=lo, ci_hi=hi,
                wilcoxon_p=pw,
                rank_biserial=float(p2.pratt_rank_biserial(a, b)),
                n_A_less=int((a < b).sum()),
                verdict=u.verdict_from_ci(lo, hi),
                prespecified=int(quantity == 'rel_swing'
                                 and kind == 'interictal'
                                 and (th, gg) == PRIMARY_CELL),
                n_patients=len(a)))
    return pd.DataFrame(out)


def m1_verdict(rows):
    """HOLDS if B is less stable at three or four frequencies (the 097
    direction), REVERSES if A is less stable at three or four, else MIXED."""
    n_a = int((rows['verdict'] == 'A less stable').sum())
    n_b = int((rows['verdict'] == 'B less stable').sum())
    if n_b >= 3:
        return 'HOLDS', n_a, n_b
    if n_a >= 3:
        return 'REVERSES', n_a, n_b
    return 'MIXED', n_a, n_b


# =============================================================================
# PART 2 ANALYSIS - scoring the rungs
# =============================================================================

def readout_features(res, rung, f0_list):
    """8 channels x 4 frequencies as 32 log-transformed features."""
    blocks = [res['vals'][(rung, f0)] for f0 in f0_list]
    return np.log(np.maximum(np.column_stack(blocks), LOG_FLOOR))


def score_rungs(results, f0_list, verbose=True):
    """Scalar scores (nothing fitted) and the 32-feature leave-one-patient-out
    shrinkage-LDA readout, for every labelling, seed and rung."""
    import pandas as pd
    by = {r['subject']: r for r in results}
    subjects = sorted(by)
    scal = {s: {k: np.nanmean(v, axis=1) for k, v in by[s]['vals'].items()}
            for s in subjects}
    feat = {s: {rg: readout_features(by[s], rg, f0_list) for rg in RUNGS}
            for s in subjects}
    sc_rows, rd_rows = [], []
    for lab in LABELLINGS:
        for seed in SEEDS:
            sel = {s: p2.select_windows(dict(kind=by[s]['kind']), lab, seed)
                   for s in subjects}
            usable = [s for s in subjects
                      if len(np.unique(sel[s][1])) >= 2]
            for s in usable:
                idx, y = sel[s]
                for rg in RUNGS:
                    for f0 in f0_list:
                        v = scal[s][(rg, f0)][idx]
                        ok = np.isfinite(v)
                        if len(np.unique(y[ok])) < 2:
                            continue
                        a = p2.auc_safe(y[ok], v[ok])
                        if a is None:
                            continue
                        sc_rows.append(dict(
                            patient=s, labelling=lab, rung=rg, f0=float(f0),
                            seed=seed, auc=round(float(a), 6),
                            auc_oracle=round(float(p2.cal(a)), 6)))
            for rg in RUNGS:
                for test in usable:
                    tr = [s for s in usable if s != test]
                    ite, yte = sel[test]
                    ytr = np.concatenate([sel[s][1] for s in tr])
                    Xtr = np.vstack([feat[s][rg][sel[s][0]] for s in tr])
                    Xte = feat[test][rg][ite]
                    sco = p2.run_fold_lda(Xtr, ytr, Xte)
                    a = p2.auc_safe(yte, sco)
                    if a is None:
                        continue
                    rd_rows.append(dict(
                        patient=test, labelling=lab, rung=rg, seed=seed,
                        auc=round(float(a), 6),
                        auc_oracle=round(float(p2.cal(a)), 6)))
            if verbose:
                log(f'  scored {lab} seed {seed}')
    return pd.DataFrame(sc_rows), pd.DataFrame(rd_rows)


def score_name(f0=None):
    return 'readout32' if f0 is None else f'scalar {f0:g} Hz'


def twin_overall(sc, rd, f0_list):
    """Per seed the mean over patients, then the mean and SD over seeds."""
    import pandas as pd
    rows = []
    for lab in LABELLINGS:
        for rg in RUNGS:
            for f0 in list(f0_list) + [None]:
                if f0 is None:
                    s = rd[(rd['labelling'] == lab) & (rd['rung'] == rg)]
                else:
                    s = sc[(sc['labelling'] == lab) & (sc['rung'] == rg)
                           & (sc['f0'] == f0)]
                if not len(s):
                    continue
                per_seed = s.groupby('seed')['auc'].mean()
                per_seed_o = s.groupby('seed')['auc_oracle'].mean()
                rows.append(dict(
                    labelling=lab, rung=rg, score=score_name(f0),
                    mean_over_seeds=float(per_seed.mean()),
                    sd_over_seeds=float(per_seed.std(ddof=1)),
                    mean_oracle=float(per_seed_o.mean()),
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


def twin_paired(sc, rd, f0_list):
    """Paired over the 22 patients on seed-averaged AUCs.

    Holm adjustment is applied within each (comparison, labelling) family of
    the four scalar frequencies; the 32-feature readout is a family of one, so
    its Holm-adjusted p equals its raw p.
    """
    import pandas as pd
    rows = []
    for lab in LABELLINGS:
        for name, hi_rg, lo_rg in COMPARISONS:
            for f0 in list(f0_list) + [None]:
                if f0 is None:
                    s = rd[rd['labelling'] == lab]
                    piv = s.pivot_table(index='patient', columns='rung',
                                        values='auc', aggfunc='mean')
                else:
                    s = sc[(sc['labelling'] == lab) & (sc['f0'] == f0)]
                    piv = s.pivot_table(index='patient', columns='rung',
                                        values='auc', aggfunc='mean')
                if hi_rg not in piv or lo_rg not in piv:
                    continue
                pp = piv[[hi_rg, lo_rg]].dropna()
                a = pp[hi_rg].to_numpy(float)
                b = pp[lo_rg].to_numpy(float)
                if len(a) < 3:
                    continue
                lo, hi = p2.boot_mean_ci(a - b)
                pw, _ = p2.wilcoxon_pratt(a, b)
                rows.append(dict(
                    comparison=name, labelling=lab, score=score_name(f0),
                    f0=(np.nan if f0 is None else float(f0)),
                    mean_hi=float(a.mean()), mean_lo=float(b.mean()),
                    mean_diff=float((a - b).mean()), ci_lo=lo, ci_hi=hi,
                    wilcoxon_p=pw, holm_p=np.nan,
                    rank_biserial=float(p2.pratt_rank_biserial(a, b)),
                    n_patients=int(len(a))))
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    for (name, lab), idx in df[df['score'] != 'readout32'].groupby(
            ['comparison', 'labelling']).groups.items():
        idx = list(idx)
        df.loc[idx, 'holm_p'] = holm(df.loc[idx, 'wilcoxon_p'].to_numpy())
    m = df['score'] == 'readout32'
    df.loc[m, 'holm_p'] = df.loc[m, 'wilcoxon_p']
    return df


def t1_block(tp):
    """The pre-declared T1 row: rung 2A minus rung 0, 32-feature readout,
    strict labelling."""
    s = tp[(tp['comparison'] == T1_COMPARISON)
           & (tp['score'] == 'readout32')
           & (tp['labelling'] == 'strict')]
    if not len(s):
        return dict(ok=False, verdict='NOT COMPUTED')
    r = s.iloc[0]
    if r['ci_lo'] > 0:
        verdict = 'PASS'
    elif r['ci_hi'] < 0:
        verdict = 'REVERSED'
    else:
        verdict = 'NO DIFFERENCE'
    return dict(comparison=T1_COMPARISON, score='readout32',
                labelling='strict',
                mean_rung2A=round(float(r['mean_hi']), 6),
                mean_rung0=round(float(r['mean_lo']), 6),
                mean_diff=round(float(r['mean_diff']), 6),
                ci_lo=round(float(r['ci_lo']), 6),
                ci_hi=round(float(r['ci_hi']), 6),
                wilcoxon_p=float(r['wilcoxon_p']),
                rank_biserial=round(float(r['rank_biserial']), 4),
                n_patients=int(r['n_patients']),
                p2rev02_lda_bar=P2REV02_LDA_BAR,
                verdict=verdict, ok=True)


# =============================================================================
# FIGURES
# =============================================================================

def make_figures(adf, m1df, ov, sc):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cols = {3.0: 'tab:blue', 6.0: 'tab:orange', 10.0: 'tab:green',
            20.0: 'tab:red'}

    # ---- matched_swing.png ------------------------------------------------
    sub = adf[(adf['quantity'] == 'rel_swing')
              & (adf['kind'] == 'interictal')]
    fig, axes = plt.subplots(1, len(M1_CELLS), figsize=(11, 5.2))
    axes = np.atleast_1d(axes).ravel()
    for ax, (th, gg) in zip(axes, M1_CELLS):
        lim = [1e9, -1e9]
        for f0 in F0_LIST:
            s = sub[(sub['theta'] == th) & (sub['g'] == gg)
                    & (sub['f0'] == f0)]
            piv = s.pivot_table(index='patient', columns='method',
                                values='mean').dropna()
            if 'A' not in piv or 'B' not in piv:
                continue
            ax.scatter(piv['B'], piv['A'], s=22, alpha=0.85,
                       color=cols.get(f0, 'k'), label=f'{f0:g} Hz')
            lim[0] = min(lim[0], piv.min().min())
            lim[1] = max(lim[1], piv.max().max())
        if lim[0] < lim[1]:
            pad = 0.03 * (lim[1] - lim[0])
            ax.plot([lim[0] - pad, lim[1] + pad], [lim[0] - pad, lim[1] + pad],
                    'k--', lw=1)
            ax.set_xlim(lim[0] - pad, lim[1] + pad)
            ax.set_ylim(lim[0] - pad, lim[1] + pad)
        ax.set_xlabel('Method B relative swing of $p_E$')
        ax.set_ylabel('Method A relative swing of $p_E$')
        ax.set_title(f'matched level, theta = {th:g}, g = {gg:g}')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle('PROMPT 098 Part 1: relative swing at matched mean $p_E$ '
                 f'= {MATCH_TARGET:g} (one point per patient)')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'matched_swing.png', dpi=140)
    plt.close(fig)

    # ---- twin_ladder.png -------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    names = [score_name(f0) for f0 in F0_LIST] + [score_name(None)]
    for ax, lab in zip(axes, LABELLINGS):
        xs = np.arange(len(names))
        for rg in RUNGS:
            ys, es = [], []
            for nm in names:
                s = ov[(ov['labelling'] == lab) & (ov['rung'] == rg)
                       & (ov['score'] == nm)]
                ys.append(float(s['mean_over_seeds'].iloc[0])
                          if len(s) else np.nan)
                es.append(float(s['sd_over_seeds'].iloc[0])
                          if len(s) else np.nan)
            ax.errorbar(xs, ys, yerr=es, marker='o', capsize=3,
                        label=f'rung {rg}')
        ax.axhline(P2REV02_LDA_BAR, color='k', ls=':', lw=1.2,
                   label=f'P2REV-02 tangent LDA {P2REV02_LDA_BAR:g}')
        ax.axhline(0.5, color='grey', ls='-', lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(names, rotation=20, ha='right')
        ax.set_ylabel('mean per-patient AUC over 10 seeds')
        ax.set_title(f'{lab} labelling')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle('PROMPT 098 Part 2: the classical twin ladder')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'twin_ladder.png', dpi=140)
    plt.close(fig)


# =============================================================================
# SUMMARY
# =============================================================================

def _tbl(lines, header, rows):
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '|'.join(['---'] * len(header)) + '|')
    for r in rows:
        lines.append('| ' + ' | '.join(r) + ' |')
    lines.append('')


def write_summary(tests, adf, m1df, cal, ov, tp, sc):
    g1 = tests['guard1']
    g2 = tests['guard2']
    g3 = tests['guard3']
    g4 = tests['guard4']
    L = []
    L.append('# PROMPT 098 - Fed E/I unit: wiring at matched level, then the '
             'classical twin')
    L.append('')
    L.append(f"**Generated:** {datetime.now():%Y-%m-%d}")
    L.append('**Script:** `scripts/prompt098_matched_and_twin.py`')
    L.append('**Depends on:** PROMPT 097 (the unit, its calibration, its '
             'window cache and helpers); P2REV-02 (window plan, '
             '`select_windows`, `run_fold_lda`)')
    L.append('')
    L.append('Part 1 repeats PROMPT 097\'s Method A against Method B at a '
             'matched excitatory level: each method gets its own pump size, '
             'found with the couplings on, so that the mean $p_E$ over all '
             'interictal windows and all 8 channels after burn-in is '
             f'{MATCH_TARGET:g} $\\pm$ {MATCH_TOL:g}. Part 2 builds a four-rung '
             'ladder from a linear band-power measure up to the full unit. '
             'The unit itself is imported from PROMPT 097 unchanged.')
    L.append('')
    L.append('Rung 0 is the classical twin of the pump:')
    L.append('')
    L.append('$$a_n = \\sqrt{1-\\gamma}\\,\\left(a_{n-1} + x_n\\,'
             'e^{-i\\varphi_n}\\right), \\qquad a_{-1} = 0, \\qquad '
             '\\varphi_n = \\frac{2\\pi f_0 n}{f_s}$$')
    L.append('')
    L.append('and its value is the mean of $|a_n|^2$ after burn-in; the leak '
             'multiplies after the input is added, matching the unit\'s '
             'pump-then-leak order.')
    L.append('')
    L.append(f"Conventions: {tests['n_patients']} patients, "
             f"{g1['n_windows']} windows, 8 channels, $\\gamma$ = {GAMMA}, "
             f"$f_0$ = 3, 6, 10, 20 Hz, cells $\\theta = g = 0.2$ (primary) "
             f"and $\\theta = 0.4$, $g = 0.2$, burn-in {BURN_IN_SEC} s, exact "
             '4x4 density-matrix simulation, strict labelling primary and '
             'preictal-inclusive secondary, seeds 0-9.')
    L.append('')
    L.append('---')
    L.append('')
    L.append('## Guards')
    L.append('')
    L.append(f"**Guard 1 - PROMPT 097's guards 1, 2 and 3, by import.** "
             f"Guard 1: {g1['n_windows']} windows rebuilt from the EDFs, "
             f"largest absolute difference between the recomputed 8x8 "
             f"Ledoit-Wolf covariance and the cached P2REV-02 row "
             f"{g1['max_abs_cov_diff']:.3e} (tolerance {g1['tol']:g}), "
             f"{g1['meta_mismatches']} metadata mismatches, "
             f"{g1['n_patients']} patients; PROMPT 097's cached samples "
             f"differ from the rebuild by {g1['cache_max_dev']:.3e}. "
             f"Guard 2: on {g1['g097_2']['n_density_matrices']} random "
             f"two-qubit density matrices the worst trace error over the four "
             f"steps is "
             f"{max(v['trace_err'] for v in g1['g097_2']['per_step'].values()):.3e}"
             f" (tolerance {g1['g097_2']['trace_tol']:g}) and the smallest "
             f"eigenvalue "
             f"{min(v['min_eig'] for v in g1['g097_2']['per_step'].values()):.3e}"
             f". Guard 3: mean $p_E$ over the last 10 s is "
             f"{g1['g097_3']['on']['mean_pE_tail']:.6f} at $f$ = 10 Hz "
             f"(reference 0.245 +/- 0.005) and "
             f"{g1['g097_3']['off']['mean_pE_tail']:.3e} at $f$ = 20 Hz "
             f"(below 0.002), with $p_I$ exactly 0.")
    L.append('')
    L.append(f"**Guard 2 - rung 2 reproduces PROMPT 097.** Mean $p_E$ per "
             f"patient, method, frequency and kind at the primary cell "
             f"against `results/prompt097/patient_means.csv.gz`: "
             f"{g2['n_compared']} values compared, largest absolute "
             f"difference {g2['max_abs_diff_rounded']:.3e} once the "
             f"recomputation is rounded to the reference table's "
             f"{g2['reference_decimals']} decimals (tolerance {g2['tol']:g}), "
             f"{g2['max_abs_diff_raw']:.3e} unrounded, "
             f"{g2['n_window_count_mismatches']} window-count mismatches.")
    L.append('')
    rows = [[f'{f0:g}', f"{v['mean_rung0']:.6g}",
             f"{v['mean_pE_scaled']:.6g}",
             f"{v['rel_diff_of_means']:.3e}",
             f"{v['max_rel_diff_per_series']:.3e}"]
            for f0, v in g3['per_f0'].items()]
    L.append(f"**Guard 3 - rung 0 is the small-pump limit.** On "
             f"{g3['n_windows']} windows ({g3['n_series']} series) of "
             f"{g3['subject']}, with $\\eta$ = {g3['eta']:g} and the "
             f"couplings off, mean $p_E$ divided by $(\\eta/2)^2$ against the "
             f"rung-0 value (bar {g3['rel_tol']:g} relative):")
    L.append('')
    _tbl(L, ['$f_0$ (Hz)', 'rung 0', 'mean $p_E$ / $(\\eta/2)^2$',
             'relative difference of means', 'worst per series'], rows)
    L.append(f"**Guard 4 - matching reached.** {len(g4['eta'])} $\\eta$ "
             f"values ({len(F0_LIST)} frequencies x 2 methods x "
             f"{len(M1_CELLS)} cells), each inside the target band "
             f"{g4['target']:g} +/- {g4['tol']:g}, "
             f"{g4['total_evaluations']} cohort evaluations in all.")
    L.append('')
    L.append('## Part 1 - wiring difference at matched level')
    L.append('')
    rows = []
    for (th, gg) in M1_CELLS:
        for m in METHODS:
            for f0 in F0_LIST:
                k = eta_key(m, th, gg, f0)
                rows.append([f'$\\theta$ = {th:g}, $g$ = {gg:g}', m,
                             f'{f0:g}', f"{g4['eta'][k]:.6f}",
                             f"{g4['mean_pE'][k]:.4f}",
                             str(g4['rounds'][k])])
    _tbl(L, ['cell', 'method', '$f_0$ (Hz)', '$\\eta$',
             'mean coupled $p_E$', 'bisection rounds'], rows)
    L.append('### M1 (pre-declared) - relative swing of $p_E$, primary cell')
    L.append('')
    m1 = tests['M1']
    rows = [[f"{d['f0']:g}", f"{d['mean_A']:.4f}", f"{d['mean_B']:.4f}",
             f"{d['mean_diff']:+.4f}",
             f"[{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}]",
             f"{d['wilcoxon_p']:.4g}", f"{d['rank_biserial']:+.3f}",
             d['verdict']] for d in m1['per_f0']]
    _tbl(L, ['$f_0$ (Hz)', 'mean A', 'mean B', 'A - B', '95 % CI',
             'Wilcoxon p', '$r_{rb}$', 'verdict'], rows)
    L.append(f"**Verdict M1: {m1['overall']}** (A less stable at "
             f"{m1['n_A_less_stable']} of {len(F0_LIST)} frequencies, B less "
             f"stable at {m1['n_B_less_stable']}).")
    L.append('')
    L.append(f'### Reported without a verdict - $\\theta$ = '
             f'{FLIP_CELL[0]:g}, $g$ = {FLIP_CELL[1]:g}')
    L.append('')
    s = m1df[(m1df['quantity'] == 'rel_swing')
             & (m1df['kind'] == 'interictal')
             & (m1df['theta'] == FLIP_CELL[0])
             & (m1df['g'] == FLIP_CELL[1])].sort_values('f0')
    rows = [[f"{r['f0']:g}", f"{r['mean_A']:.4f}", f"{r['mean_B']:.4f}",
             f"{r['mean_diff']:+.4f}",
             f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]",
             f"{r['wilcoxon_p']:.4g}", f"{r['rank_biserial']:+.3f}",
             r['verdict']] for _, r in s.iterrows()]
    _tbl(L, ['$f_0$ (Hz)', 'mean A', 'mean B', 'A - B', '95 % CI',
             'Wilcoxon p', '$r_{rb}$', 'verdict'], rows)
    L.append('Mean $p_I$, lag of $p_I$ behind $p_E$ and the 1/e '
             'autocorrelation time of $p_E$, interictal windows, by method, '
             'frequency and cell:')
    L.append('')
    rows = []
    for (th, gg) in M1_CELLS:
        for f0 in F0_LIST:
            r = []
            for q in ('mean_pI', 'lag_ms', 'ac_time_ms'):
                for m in METHODS:
                    s = adf[(adf['quantity'] == q)
                            & (adf['kind'] == 'interictal')
                            & (adf['theta'] == th) & (adf['g'] == gg)
                            & (adf['f0'] == f0) & (adf['method'] == m)]
                    r.append(f"{s['mean'].mean():.4f}" if len(s) else '-')
            rows.append([f'{th:g}, {gg:g}', f'{f0:g}'] + r)
    _tbl(L, ['$\\theta$, $g$', '$f_0$ (Hz)', '$p_I$ A', '$p_I$ B',
             'lag A (ms)', 'lag B (ms)', '$\\tau_{1/e}$ A (ms)',
             '$\\tau_{1/e}$ B (ms)'], rows)
    L.append('## Part 2 - the classical twin')
    L.append('')
    L.append('Rungs: 0 linear band power through the unit\'s own filter; '
             '1 one leaking qubit with the couplings off; 2A and 2B the full '
             'unit at the primary cell under Method A and Method B. Rungs 1, '
             '2A and 2B use PROMPT 097\'s uncoupled calibration '
             '($\\eta$ = '
             + ', '.join(f"{tests['eta097'][str(f0)]:.6g} at {f0:g} Hz"
                         for f0 in F0_LIST) + ').')
    L.append('')
    for lab in LABELLINGS:
        L.append(f'### Ladder, {lab} labelling (mean per-patient AUC over 10 '
                 'seeds, oracle in brackets)')
        L.append('')
        names = [score_name(f0) for f0 in F0_LIST] + [score_name(None)]
        rows = []
        for rg in RUNGS:
            r = [f'{rg}']
            for nm in names:
                s = ov[(ov['labelling'] == lab) & (ov['rung'] == rg)
                       & (ov['score'] == nm)]
                if len(s):
                    v = s.iloc[0]
                    r.append(f"{v['mean_over_seeds']:.4f} "
                             f"({v['mean_oracle']:.4f})")
                else:
                    r.append('-')
            rows.append(r)
        _tbl(L, ['rung'] + names, rows)
    L.append(f'The P2REV-02 tangent-space LDA bar is '
             f'{P2REV02_LDA_BAR:g} over 10 seeds (36 trained features, strict '
             'labelling), printed for reference only.')
    L.append('')
    L.append('### Paired tests on seed-averaged AUCs, strict labelling')
    L.append('')
    s = tp[tp['labelling'] == 'strict']
    rows = [[r['comparison'], r['score'], f"{r['mean_diff']:+.4f}",
             f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]",
             f"{r['wilcoxon_p']:.4g}", f"{r['holm_p']:.4g}",
             f"{r['rank_biserial']:+.3f}"] for _, r in s.iterrows()]
    _tbl(L, ['comparison', 'score', 'mean difference', '95 % CI',
             'Wilcoxon p', 'Holm p', '$r_{rb}$'], rows)
    t1 = tests['T1']
    L.append(f"### T1 (pre-declared) - rung 2A minus rung 0 on the "
             f"32-feature readout")
    L.append('')
    L.append(f"Mean raw AUC {t1['mean_rung2A']:.4f} (rung 2A) against "
             f"{t1['mean_rung0']:.4f} (rung 0), difference "
             f"{t1['mean_diff']:+.4f}, 95 % CI "
             f"[{t1['ci_lo']:+.4f}, {t1['ci_hi']:+.4f}], Wilcoxon p "
             f"{t1['wilcoxon_p']:.4g}, $r_{{rb}}$ "
             f"{t1['rank_biserial']:+.3f}, {t1['n_patients']} patients.")
    L.append('')
    L.append(f"**Verdict T1: {t1['verdict']}**.")
    L.append('')
    L.append('## Figures')
    L.append('')
    L.append('- `figures/matched_swing.png` - per-patient relative swing, A '
             'against B, at both cells and all four frequencies, at the '
             'matched level.')
    L.append('- `figures/twin_ladder.png` - mean per-patient AUC by rung for '
             'the four scalar scores and the 32-feature readout, both '
             'labellings, with the P2REV-02 bar.')
    L.append('')
    L.append(f"Runtime {tests['runtime_s']:.0f} s.")
    L.append('')
    (OUT_DIR / 'SUMMARY.md').write_text('\n'.join(L), encoding='utf-8')


# =============================================================================
# MAIN
# =============================================================================

def load_eta097():
    p = P097_DIR / 'cache' / 'calibration.json'
    if p.exists():
        c = json.loads(p.read_text())
        return ({f0: float(c['eta'][str(f0)]) for f0 in F0_LIST},
                'results/prompt097/cache/calibration.json')
    import pandas as pd
    c = pd.read_csv(P097_DIR / 'calibration.csv')
    return ({float(r.f0): float(r.eta) for r in c.itertuples()},
            'results/prompt097/calibration.csv')


def fail(tests, which, payload):
    tests[which] = payload
    tests['stopped_at'] = which
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / 'tests.json').write_text(
        json.dumps(tests, indent=1, default=str), encoding='utf-8')
    log(f'{which} FAILED - tests.json written, stopping')
    return 1


def main() -> int:
    t_run = time.time()
    ap = argparse.ArgumentParser(description='PROMPT 098 matched level and '
                                             'classical twin')
    ap.add_argument('--subjects', type=str, default='')
    ap.add_argument('--jobs', type=int, default=-1)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--skip-guard1', action='store_true')
    ap.add_argument('--skip-rungs', action='store_true')
    ap.add_argument('--skip-match', action='store_true')
    ap.add_argument('--skip-part1', action='store_true')
    args = ap.parse_args()

    for d in (OUT_DIR, CACHE_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    all_subjects = sorted(p.stem for p in p2.CACHE_DIR.glob('chb*.npz'))
    subjects = ([s.strip() for s in args.subjects.split(',') if s.strip()]
                if args.subjects else all_subjects)
    n_workers = (args.jobs if args.jobs > 0
                 else max(1, (__import__('os').cpu_count() or 2)))
    runner = u.make_runner(args.jobs)
    eta097, eta_src = load_eta097()
    stage = {}
    tests = dict(
        generated=f'{datetime.now():%Y-%m-%dT%H:%M:%S}',
        expectation=('Jim 2026-11-27, on PROMPT 097\'s reversed result: "the '
                     'reversed result makes sense once i think about it some '
                     'more, check the wiring difference first, then check the '
                     'classical twin, then stop, don\'t want to get off track '
                     'too far"'),
        prediction=('Part 1: the PROMPT 097 direction holds, Method A is '
                    'steadier than Method B, when both sit at the same '
                    'excitatory level. Part 2: no expectation stated.'),
        n_patients=len(subjects), subjects=subjects, dry_run=args.dry_run,
        eta097={str(f0): eta097[f0] for f0 in F0_LIST},
        eta097_source=eta_src,
        settings=dict(gamma=GAMMA, f0=F0_LIST, cells=[list(c)
                                                      for c in M1_CELLS],
                      primary_cell=list(PRIMARY_CELL),
                      burn_in_sec=BURN_IN_SEC,
                      match_target=MATCH_TARGET, match_tol=MATCH_TOL,
                      labellings=LABELLINGS, seeds=SEEDS,
                      p2rev02_lda_bar=P2REV02_LDA_BAR,
                      rungs=RUNGS, rung_label=RUNG_LABEL,
                      channels=list(QUANTUM_CHANNELS)))
    log(f'{len(all_subjects)} P2REV-02 cached patients; this run uses '
        f'{len(subjects)}: {", ".join(subjects)}')
    log(f'PROMPT 097 eta (uncoupled calibration) from {eta_src}: '
        + ', '.join(f'{f0:g} Hz {eta097[f0]:.8g}' for f0 in F0_LIST))

    # ---- GUARD 1 ---------------------------------------------------------
    log('')
    log("GUARD 1: PROMPT 097's guards 1, 2 and 3, by import")
    g1p = CACHE_DIR / 'guard1.json'
    if args.skip_guard1 and g1p.exists():
        g1 = json.loads(g1p.read_text())
        log('  reusing the cached guard 1')
    else:
        t_stage = time.time()
        res = [r for r in runner(guard1_subject, subjects) if r]
        per = {r['subject']: r for r in res}
        g1 = dict(
            n_patients=len(per),
            n_windows=int(sum(v['guard1']['n_windows']
                              for v in per.values())),
            max_abs_cov_diff=float(max(v['guard1']['max_abs_cov_diff']
                                       for v in per.values())),
            meta_mismatches=int(sum(v['guard1']['meta_mismatches']
                                    for v in per.values())),
            preprocess_max_dev=float(max(v['guard1']['preprocess_max_dev']
                                         for v in per.values())),
            count_match=bool(all(v['guard1']['count_match']
                                 for v in per.values())),
            cache_max_dev=float(max(v['cache_max_dev']
                                    for v in per.values())),
            cache_pad_max=float(max(v['cache_pad_max']
                                    for v in per.values())),
            length_mismatches=int(sum(v['length_mismatches']
                                      for v in per.values())),
            tol=p95.GUARD1_TOL,
            per_patient={k: v['guard1']['max_abs_cov_diff']
                         for k, v in per.items()},
            ok=bool(all(v['guard1']['ok'] for v in per.values())))
        g1['ok'] = bool(g1['ok'] and g1['length_mismatches'] == 0
                        and g1['cache_max_dev'] == 0.0)
        g1['g097_2'] = u.guard_operations()
        g1['g097_3'] = u.guard_resonance()
        g1['ok'] = bool(g1['ok'] and g1['g097_2']['ok'] and g1['g097_3']['ok'])
        g1['seconds'] = round(time.time() - t_stage, 1)
        if not args.dry_run:
            g1p.write_text(json.dumps(g1, indent=1, default=str),
                           encoding='utf-8')
    log(f"  097 guard 1: {g1['n_windows']} windows, max |cov - cached| "
        f"{g1['max_abs_cov_diff']:.3e} (tol {g1['tol']:g}), "
        f"{g1['meta_mismatches']} metadata mismatches, counts match "
        f"{g1['count_match']}; 097's cached samples vs the rebuild "
        f"{g1['cache_max_dev']:.3e}")
    log(f"  097 guard 2: worst trace error "
        f"{max(v['trace_err'] for v in g1['g097_2']['per_step'].values()):.3e}"
        f", smallest eigenvalue "
        f"{min(v['min_eig'] for v in g1['g097_2']['per_step'].values()):.3e}")
    log(f"  097 guard 3: mean p_E {g1['g097_3']['on']['mean_pE_tail']:.6f} at "
        f"10 Hz, {g1['g097_3']['off']['mean_pE_tail']:.3e} at 20 Hz, p_I "
        f"exactly 0 {g1['g097_3']['pI_zero']}")
    log(f"  -> {'PASS' if g1['ok'] else 'FAIL'}")
    tests['guard1'] = g1
    stage['guard1'] = g1.get('seconds')
    if not g1['ok']:
        return fail(tests, 'guard1', g1)

    # ---- GUARD 3 (cheap, independent of the rungs) ------------------------
    log('')
    log('GUARD 3: rung 0 is the small-pump limit')
    t_stage = time.time()
    g3 = guard_small_pump(subjects[0])
    for f0, v in g3['per_f0'].items():
        log(f"  f0 = {f0:4g} Hz: rung 0 {v['mean_rung0']:.6g}, mean p_E / "
            f"(eta/2)^2 {v['mean_pE_scaled']:.6g}, relative difference "
            f"{v['rel_diff_of_means']:.3e}, worst per series "
            f"{v['max_rel_diff_per_series']:.3e}")
    log(f"  -> {'PASS' if g3['ok'] else 'FAIL'}")
    tests['guard3'] = g3
    stage['guard3'] = round(time.time() - t_stage, 1)
    if not g3['ok']:
        return fail(tests, 'guard3', g3)

    # ---- the four rungs (Part 2's simulation; guard 2 needs it) -----------
    log('')
    log(f'RUNGS: {len(subjects)} patients x {len(F0_LIST)} frequencies x '
        f'4 rungs')
    t_stage = time.time()
    rungp = CACHE_DIR / 'rungs.pkl'
    rmeta = CACHE_DIR / 'rungs_meta.json'
    if args.skip_rungs and rungp.exists():
        with open(rungp, 'rb') as fh:
            rres = pickle.load(fh)
        log('  reusing the cached rung stage')
        rm = json.loads(rmeta.read_text()) if rmeta.exists() else {}
        stage['rungs'] = rm.get('seconds', round(time.time() - t_stage, 1))
    else:
        rres = [r for r in runner(rung_subject,
                                  [(s, eta097, F0_LIST, not args.dry_run)
                                   for s in subjects]) if r]
        stage['rungs'] = round(time.time() - t_stage, 1)
        if not args.dry_run:
            with open(rungp, 'wb') as fh:
                pickle.dump(rres, fh, protocol=4)
            rmeta.write_text(json.dumps(dict(
                seconds=stage['rungs'],
                patient_seconds={r['subject']: round(r['seconds'], 1)
                                 for r in rres}), indent=1), encoding='utf-8')
            sz = concat_shards(
                RUNG_SHARD_DIR, [r['subject'] for r in rres],
                CACHE_DIR / 'rung_values.csv.gz',
                'patient,file,start,kind,channel,f0,rung,value\n')
            log(f'  cache/rung_values.csv.gz {sz / 2 ** 20:.1f} MB, '
                f"{sum(r['n_rows'] for r in rres)} rows")
    tests['rungs'] = dict(
        seconds=stage['rungs'],
        worst_trace_err=float(max(r['worst_trace_err'] for r in rres)),
        n_values=int(sum(r['vals'][('0', F0_LIST[0])].size
                         for r in rres)) * len(RUNGS) * len(F0_LIST),
        patient_seconds={r['subject']: round(r['seconds'], 1) for r in rres})
    log(f"  done in {stage['rungs']:.0f}s; worst trace error "
        f"{tests['rungs']['worst_trace_err']:.3e}")

    log('')
    log('GUARD 2: rung 2 reproduces PROMPT 097')
    g2 = guard_reproduce_097(rres, F0_LIST)
    if g2.get('max_abs_diff_rounded') is None:
        log(f"  {g2.get('reason')}")
    else:
        log(f"  {g2['n_compared']} patient means compared against "
            f"{g2['reference']}: max |diff| "
            f"{g2['max_abs_diff_rounded']:.3e} rounded to "
            f"{g2['reference_decimals']} decimals (tol {G2_TOL:g}), "
            f"{g2['max_abs_diff_raw']:.3e} unrounded, "
            f"{g2['n_window_count_mismatches']} count mismatches, "
            f"{g2['n_unmatched']} unmatched rows")
    log(f"  -> {'PASS' if g2['ok'] else 'FAIL'}")
    tests['guard2'] = g2
    if not g2['ok']:
        return fail(tests, 'guard2', g2)

    # ---- GUARD 4 / PART 1: matched calibration ---------------------------
    cells = [PRIMARY_CELL] if args.dry_run else M1_CELLS
    log('')
    log(f'GUARD 4: matched calibration, couplings on, target mean p_E '
        f'{MATCH_TARGET} +/- {MATCH_TOL} '
        f'({len(cells) * 2 * len(F0_LIST)} eta values)')
    t_stage = time.time()
    matchj = CACHE_DIR / 'matched.json'
    if args.skip_match and matchj.exists():
        g4 = json.loads(matchj.read_text())
        g4['reused'] = True
        log('  reusing the cached matched calibration')
        stage['matching'] = g4.get('seconds')
    else:
        g4 = match_calibrate(subjects, runner, cells, eta097, n_workers)
        g4.pop('_etas', None)
        g4['seconds'] = round(time.time() - t_stage, 1)
        g4['reused'] = False
        stage['matching'] = g4['seconds']
        if not args.dry_run:
            matchj.write_text(json.dumps(g4, indent=1, default=str),
                              encoding='utf-8')
    for (th, gg) in cells:
        for m in METHODS:
            for f0 in F0_LIST:
                k = eta_key(m, th, gg, f0)
                e, mv = g4['eta'][k], g4['mean_pE'][k]
                log(f'  theta={th:g} g={gg:g} method {m} f0={f0:4g} Hz: eta = '
                    + ('none' if e is None else f'{e:.6f}')
                    + ('' if mv is None else f', mean coupled p_E {mv:.4f}')
                    + f", {g4['rounds'][k]} bisection rounds, "
                      f"{g4['n_eval'][k]} evaluations")
    log(f"  -> {'PASS' if g4['ok'] else 'FAIL'}")
    tests['guard4'] = g4
    if not g4['ok']:
        return fail(tests, 'guard4', g4)
    etas_m = {k: (None if v is None else float(v))
              for k, v in g4['eta'].items()}
    if not args.dry_run:
        with open(OUT_DIR / 'matched_calibration.csv', 'w',
                  newline='') as fh:
            fh.write('cell,method,f0,eta,mean_pE_coupled\n')
            for (th, gg) in cells:
                for m in METHODS:
                    for f0 in F0_LIST:
                        k = eta_key(m, th, gg, f0)
                        fh.write(f'theta={th:g};g={gg:g},{m},{f0:g},'
                                 f"{etas_m[k]:.8f},"
                                 f"{g4['mean_pE'][k]:.6f}\n")

    # ---- PART 1: the matched run -----------------------------------------
    log('')
    log(f'PART 1: {len(subjects)} patients x {len(F0_LIST)} frequencies x '
        f'2 methods x {len(cells)} cells at the matched eta')
    t_stage = time.time()
    p1p = CACHE_DIR / 'part1.pkl'
    p1meta = CACHE_DIR / 'part1_meta.json'
    if args.skip_part1 and p1p.exists():
        with open(p1p, 'rb') as fh:
            p1res = pickle.load(fh)
        log('  reusing the cached Part 1 run')
        pm = json.loads(p1meta.read_text()) if p1meta.exists() else {}
        stage['part1'] = pm.get('seconds', round(time.time() - t_stage, 1))
    else:
        p1res = [r for r in runner(part1_subject,
                                   [(s, etas_m, cells, F0_LIST,
                                     not args.dry_run)
                                    for s in subjects]) if r]
        stage['part1'] = round(time.time() - t_stage, 1)
        if not args.dry_run:
            with open(p1p, 'wb') as fh:
                pickle.dump(p1res, fh, protocol=4)
            p1meta.write_text(json.dumps(dict(
                seconds=stage['part1'],
                patient_seconds={r['subject']: round(r['seconds'], 1)
                                 for r in p1res}), indent=1),
                encoding='utf-8')
            sz = concat_shards(
                P1_SHARD_DIR, [r['subject'] for r in p1res],
                CACHE_DIR / 'matched_unit_stats.csv.gz',
                'patient,file,start,kind,channel,f0,method,theta,g,'
                + ','.join(PART1_QUANTITIES) + '\n')
            log(f'  cache/matched_unit_stats.csv.gz {sz / 2 ** 20:.1f} MB, '
                f"{sum(r['n_rows'] for r in p1res)} rows")
    ac_r = int(sum(r['ac_reached'] for r in p1res))
    ac_s = int(sum(r['ac_scored'] for r in p1res))
    tests['part1_run'] = dict(
        seconds=stage['part1'], cells=[list(c) for c in cells],
        worst_trace_err=float(max(r['worst_trace_err'] for r in p1res)),
        ac_series_scored=ac_s, ac_series_reaching_1_over_e=ac_r,
        patient_seconds={r['subject']: round(r['seconds'], 1)
                         for r in p1res})
    log(f"  done in {stage['part1']:.0f}s; worst trace error "
        f"{tests['part1_run']['worst_trace_err']:.3e}; autocorrelation fell "
        f"to 1/e in {ac_r} of {ac_s} series")

    if args.dry_run:
        _dry_run_report(subjects[0], rres, p1res, etas_m, g1, g2, g3, g4)
        log(f'dry run done in {time.time() - t_run:.0f}s')
        return 0

    # ---- ANALYSIS --------------------------------------------------------
    import pandas as pd
    log('')
    log('analysis')
    t_stage = time.time()
    adf = part1_frame(p1res)
    parts = []
    for q in PART1_QUANTITIES:
        for kind in ('interictal', 'ictal'):
            parts.append(paired_ab(adf, q, kind, cells, F0_LIST))
    m1df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    rows = m1df[m1df['prespecified'] == 1].sort_values('f0')
    verdict, n_a, n_b = m1_verdict(rows)
    tests['M1'] = dict(
        quantity='rel_swing', cell=f'theta={PRIMARY_CELL[0]:g},'
                                   f'g={PRIMARY_CELL[1]:g}',
        label='M1 - relative swing of p_E at matched mean p_E, A minus B',
        overall=verdict, n_A_less_stable=n_a, n_B_less_stable=n_b,
        per_f0=[dict(f0=float(r['f0']), mean_A=round(r['mean_A'], 6),
                     mean_B=round(r['mean_B'], 6),
                     mean_diff=round(r['mean_diff'], 6),
                     ci_lo=round(r['ci_lo'], 6), ci_hi=round(r['ci_hi'], 6),
                     wilcoxon_p=float(r['wilcoxon_p']),
                     rank_biserial=round(r['rank_biserial'], 4),
                     n_A_less=int(r['n_A_less']),
                     n_patients=int(r['n_patients']), verdict=r['verdict'])
                for _, r in rows.iterrows()])
    log(f'  M1 (rel_swing at the matched level): {verdict} '
        f'(A less stable at {n_a}/{len(F0_LIST)}, B at {n_b})')
    for d in tests['M1']['per_f0']:
        log(f"    f0 = {d['f0']:4g} Hz: A {d['mean_A']:.4f} vs B "
            f"{d['mean_B']:.4f}, diff {d['mean_diff']:+.4f} "
            f"[{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}], p "
            f"{d['wilcoxon_p']:.4g}, r_rb {d['rank_biserial']:+.3f} "
            f"-> {d['verdict']}")
    flip = m1df[(m1df['quantity'] == 'rel_swing')
                & (m1df['kind'] == 'interictal')
                & (m1df['theta'] == FLIP_CELL[0])
                & (m1df['g'] == FLIP_CELL[1])].sort_values('f0')
    tests['M1_flip_cell'] = [
        dict(f0=float(r['f0']), mean_A=round(r['mean_A'], 6),
             mean_B=round(r['mean_B'], 6),
             mean_diff=round(r['mean_diff'], 6),
             ci_lo=round(r['ci_lo'], 6), ci_hi=round(r['ci_hi'], 6),
             wilcoxon_p=float(r['wilcoxon_p']),
             rank_biserial=round(r['rank_biserial'], 4),
             n_patients=int(r['n_patients']), verdict=r['verdict'])
        for _, r in flip.iterrows()]
    for d in tests['M1_flip_cell']:
        log(f"    theta=0.4 f0 = {d['f0']:4g} Hz: diff "
            f"{d['mean_diff']:+.4f} [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}] "
            f"-> {d['verdict']}")

    sc, rd = score_rungs(rres, F0_LIST)
    ov = twin_overall(sc, rd, F0_LIST)
    tp = twin_paired(sc, rd, F0_LIST)
    tests['T1'] = t1_block(tp)
    tests['twin_overall'] = ov.round(6).to_dict('records')
    log(f"  T1 (rung 2A - rung 0, 32-feature readout, strict): "
        f"{tests['T1']['verdict']} (2A {tests['T1']['mean_rung2A']:.4f} vs 0 "
        f"{tests['T1']['mean_rung0']:.4f}, diff "
        f"{tests['T1']['mean_diff']:+.4f} [{tests['T1']['ci_lo']:+.4f}, "
        f"{tests['T1']['ci_hi']:+.4f}])")
    for lab in LABELLINGS:
        for rg in RUNGS:
            s = ov[(ov['labelling'] == lab) & (ov['rung'] == rg)]
            txt = ' '.join(
                f"{r['score'].replace('scalar ', '').replace(' Hz', 'Hz')}"
                f" {r['mean_over_seeds']:.4f}" for _, r in s.iterrows())
            log(f'  ladder {lab} rung {rg}: {txt}')
    for _, r in tp[tp['labelling'] == 'strict'].iterrows():
        log(f"  {r['comparison']} ({r['score']}): {r['mean_diff']:+.4f} "
            f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}], p "
            f"{r['wilcoxon_p']:.4g}, Holm {r['holm_p']:.4g}")

    log('')
    log('writing tables')
    rnd = {c: 6 for c in ('mean_A', 'mean_B', 'mean_diff', 'ci_lo', 'ci_hi',
                          'rank_biserial')}
    rnd['wilcoxon_p'] = 12
    u.write_csv(OUT_DIR / 'matched_tests.csv', m1df.round(rnd),
                ['quantity', 'kind', 'cell', 'theta', 'g', 'f0', 'mean_A',
                 'mean_B', 'mean_diff', 'ci_lo', 'ci_hi', 'wilcoxon_p',
                 'rank_biserial', 'n_A_less', 'verdict', 'prespecified',
                 'n_patients'])
    adf.round(8).to_csv(OUT_DIR / 'matched_patient_means.csv.gz', index=False)
    sc.to_csv(OUT_DIR / 'twin_scalar_auc.csv.gz', index=False)
    u.write_csv(OUT_DIR / 'twin_readout_auc.csv', rd,
                ['patient', 'labelling', 'rung', 'seed', 'auc', 'auc_oracle'])
    u.write_csv(OUT_DIR / 'twin_overall.csv', ov.round(6),
                ['labelling', 'rung', 'score', 'mean_over_seeds',
                 'sd_over_seeds', 'mean_oracle', 'n_patients', 'n_seeds'])
    rnd2 = {c: 6 for c in ('mean_hi', 'mean_lo', 'mean_diff', 'ci_lo',
                           'ci_hi', 'rank_biserial')}
    rnd2['wilcoxon_p'] = 12
    rnd2['holm_p'] = 12
    u.write_csv(OUT_DIR / 'twin_paired_tests.csv', tp.round(rnd2),
                ['comparison', 'labelling', 'score', 'mean_diff', 'ci_lo',
                 'ci_hi', 'wilcoxon_p', 'holm_p', 'rank_biserial',
                 'mean_hi', 'mean_lo', 'n_patients'])
    make_figures(adf, m1df, ov, sc)
    stage['analysis'] = round(time.time() - t_stage, 1)
    tests['stage_seconds'] = stage
    tests['runtime_s'] = round(sum(v for v in stage.values() if v), 1)
    tests['wall_seconds_this_invocation'] = round(time.time() - t_run, 1)
    (OUT_DIR / 'tests.json').write_text(
        json.dumps(tests, indent=1, default=str), encoding='utf-8')
    write_summary(tests, adf, m1df, g4, ov, tp, sc)
    log(f"done in {tests['runtime_s']:.0f}s")
    return 0


def _dry_run_report(subject, rres, p1res, etas_m, g1, g2, g3, g4):
    log('')
    log('=' * 78)
    log(f'DRY RUN REPORT ({subject} only, primary cell theta = g = 0.2)')
    log('=' * 78)
    log(f"guard 1 (097's guards 1, 2, 3 by import): {g1['n_windows']} "
        f"windows, max |cov - cached| {g1['max_abs_cov_diff']:.3e}, "
        f"{g1['meta_mismatches']} metadata mismatches, cached samples vs "
        f"rebuild {g1['cache_max_dev']:.3e}; 097 guard 2 worst trace error "
        f"{max(v['trace_err'] for v in g1['g097_2']['per_step'].values()):.3e}"
        f"; 097 guard 3 mean p_E {g1['g097_3']['on']['mean_pE_tail']:.6f} "
        f"-> {'PASS' if g1['ok'] else 'FAIL'}")
    log(f"guard 2 (rung 2 reproduces 097): {g2['n_compared']} patient means, "
        f"max |diff| {g2['max_abs_diff_rounded']:.3e} rounded / "
        f"{g2['max_abs_diff_raw']:.3e} unrounded "
        f"-> {'PASS' if g2['ok'] else 'FAIL'}")
    log(f"guard 3 (rung 0 is the small-pump limit): worst relative "
        f"difference {g3['worst_rel_diff_of_means']:.3e} (bar "
        f"{g3['rel_tol']:g}) -> {'PASS' if g3['ok'] else 'FAIL'}")
    log(f"guard 4 (matching reached): {'PASS' if g4['ok'] else 'FAIL'}")
    log('')
    log('matched eta at the primary cell (on this dry run\'s interictal '
        'windows only), target mean coupled p_E '
        f'{MATCH_TARGET:g} +/- {MATCH_TOL:g}:')
    eta097, _ = load_eta097()
    log(f"{'method':>7s} {'f0 (Hz)':>8s} {'eta':>10s} "
        f"{'mean coupled p_E':>17s} {'097 eta':>10s} {'ratio':>7s}")
    for m in METHODS:
        for f0 in F0_LIST:
            k = eta_key(m, PRIMARY_CELL[0], PRIMARY_CELL[1], f0)
            log(f'{m:>7s} {f0:8g} {etas_m[k]:10.6f} '
                f"{g4['mean_pE'][k]:17.4f} {eta097[f0]:10.6f} "
                f'{etas_m[k] / eta097[f0]:7.3f}')
    log('')
    res = {r['subject']: r for r in rres}[subject]
    meta = u.load_meta(subject)
    want = u.detail_windows(subject)
    log('rung values at f0 = 6 Hz, channel 1 (three interictal and three '
        'ictal windows):')
    log(f"{'kind':11s} {'window':>6s} {'start':>8s}  {'rung 0':>12s} "
        f"{'rung 1':>10s} {'rung 2A':>10s} {'rung 2B':>10s}")
    for i in want:
        kd = KIND_NAME[int(meta['kind'][i])]
        st = float(meta['start'][i])
        vals = [res['vals'][(rg, 6.0)][i, 0] for rg in RUNGS]
        log(f'{kd:11s} {i:6d} {st:8.1f}  {vals[0]:12.6g} '
            f'{vals[1]:10.6f} {vals[2]:10.6f} {vals[3]:10.6f}')
    log('')
    log(f"Part 1 exercised at the primary cell: worst trace error "
        f"{max(r['worst_trace_err'] for r in p1res):.3e}")
    log('=' * 78)


if __name__ == '__main__':
    raise SystemExit(main())
