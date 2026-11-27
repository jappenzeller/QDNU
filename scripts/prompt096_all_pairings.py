#!/usr/bin/env python3
"""
================================================================================
PROMPT 096 - All channel pairings (105 pairings, 840 configurations)
================================================================================

The squeezing-unit decomposition needs the eight channels grouped into four
two-variable units. There are 105 ways to split eight channels into four pairs,
and within a pair which channel is listed first also changes the result, which
gives 840 distinct configurations. This prompt runs the decomposition under
every one of them, so no single pairing is assumed.

Exploratory. There is no pass or fail apart from the guards, and no Verdict
lines, because nothing is pre-declared.

--------------------------------------------------------------------------------
EXPECTATION BLOCK  (written into this script before it was run)
--------------------------------------------------------------------------------

    Jim's stated expectation (2026-11-26): "i think the complete pairings will
    show some interesting latent space dynamics, may point to more useful
    design"

--------------------------------------------------------------------------------
DESIGN
--------------------------------------------------------------------------------

Data is `results/p2rev02/cache/chbNN.npz` only: the cached 8x8 Ledoit-Wolf
correlation matrices, their kinds, seizure ids and start times. No EDF is read
and that cache is never written to.

Matchings are enumerated in a fixed order (see `enumerate_matchings`). For
matching m with pairs (a1,b1)..(a4,b4) the channels are reordered as
(a1,a2,a3,a4, b1,b2,b3,b4) and the reordered covariance C_q is decomposed with

    Omega = [[0, I_4], [-I_4, 0]],   C_q = S D S^T,   S^T Omega S = Omega

giving four noise levels nu_1 >= .. >= nu_4, four squeezes r_k = log sigma_k(S)
and r_tot = sum_k r_k. The decomposition, its checks and Omega are imported
from scripts/prompt095_phase_pairing.py; nothing is re-implemented here.

Orientation: swapping inside all four pairs at once changes nothing, so the
first pair is held as listed and the other three are swapped in every
combination: 105 x 2^3 = 840 configurations.

Everything is seeded from zlib.crc32; hash() is never used. BLAS is pinned to
one thread per worker. The per-window array is float32 and untracked.

Usage:
    python scripts/prompt096_all_pairings.py [--subjects chb01,...]
                                             [--dry-run] [--jobs N]
                                             [--seeds 0,1,...]
"""

from __future__ import annotations

import argparse
import csv
import gzip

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

import p2rev02_classical_rerun as p2            # noqa: E402
import prompt095_phase_pairing as p95           # noqa: E402
from sagemaker.train_full_cohort import QUANTUM_CHANNELS  # noqa: E402

OUT_DIR = PROJECT_ROOT / 'results' / 'prompt096'
FIG_DIR = OUT_DIR / 'figures'

N_CH = 8
N_UNITS = 4                     # four two-variable units
OMEGA4 = p95.omega_matrix(N_UNITS)
N_MATCHINGS = 105
N_ORIENT = 8                    # 2^4 / 2, first pair held as listed
N_CONFIG = N_MATCHINGS * N_ORIENT   # 840

GUARD1_RELTOL = 1e-8
GUARD2_TOL = 1e-8
GUARD2_DRAWS = 200
DECOMP_TOL = p95.DECOMP_TOL     # 1e-8, the PROMPT 095 tolerance
LDA_BAR = 0.774                 # P2REV-02 tangent-space LDA, printed for reference only
PCA_TARGET = 0.95
N_RANDOM_DRAWS = 100
MAX_FREE_ENTRIES = N_CH * (N_CH - 1) // 2   # 28 off-diagonal entries of a correlation matrix

SEEDS = p2.SEEDS
LABELLINGS = p2.LABELLINGS
PRIMARY_LABELLING = 'strict'
KIND_INTER, KIND_ICTAL, KIND_PREICTAL = p2.KIND_INTER, p2.KIND_ICTAL, p2.KIND_PREICTAL
KIND_NAME = {KIND_INTER: 'interictal', KIND_ICTAL: 'ictal',
             KIND_PREICTAL: 'preictal'}

log = p95.log
crc_seed = p95.crc_seed


# =============================================================================
# CONFIGURATIONS
# =============================================================================

def enumerate_matchings(n: int = N_CH):
    """The 105 perfect matchings of {0..n-1} in a fixed, documented order.

    Depth first: take the smallest unmatched channel and pair it with each
    larger unmatched channel in increasing order, then recurse on the rest.
    Matching 0 is (0,1)(2,3)(4,5)(6,7); matching 104 is (0,7)(1,6)(2,5)(3,4).
    Each pair is written with the smaller channel first; orientation is applied
    afterwards.
    """
    def rec(rem):
        if not rem:
            yield []
            return
        a = rem[0]
        for i in range(1, len(rem)):
            b = rem[i]
            for tail in rec(rem[1:i] + rem[i + 1:]):
                yield [(a, b)] + tail
    out = list(rec(list(range(n))))
    assert len(out) == N_MATCHINGS, len(out)
    return out


def oriented_pairs(pairs, orientation: int):
    """Orientation o in 0..7 read as a 3-bit mask, bit j (LSB first) swapping
    pair j+1. The first pair is always kept as listed, which is what makes the
    840 configurations distinct: swapping inside all four pairs at once is the
    identity on nu and r (guard 2a)."""
    out = [pairs[0]]
    for j in range(1, N_UNITS):
        a, b = pairs[j]
        out.append((b, a) if (orientation >> (j - 1)) & 1 else (a, b))
    return out


def perm_of(pairs):
    """(a1,a2,a3,a4, b1,b2,b3,b4) for pairs ((a1,b1)..(a4,b4))."""
    return np.array([p[0] for p in pairs] + [p[1] for p in pairs], dtype=int)


def build_configurations():
    """config_id -> (matching_id, orientation, oriented pairs, permutation)."""
    matchings = enumerate_matchings()
    rows, perms = [], []
    cid = 0
    for mid, pairs in enumerate(matchings):
        for o in range(N_ORIENT):
            op = oriented_pairs(pairs, o)
            rows.append(dict(config_id=cid, matching_id=mid, orientation=o,
                             pairs='|'.join(f'{a}>{b}' for a, b in op),
                             pairs_named='|'.join(
                                 f'{QUANTUM_CHANNELS[a]}>{QUANTUM_CHANNELS[b]}'
                                 for a, b in op)))
            perms.append(perm_of(op))
            cid += 1
    assert cid == N_CONFIG, cid
    return matchings, rows, np.array(perms)


def unordered_pairs_of_config(pairs_str: str):
    out = []
    for tok in pairs_str.split('|'):
        a, b = tok.split('>')
        out.append(tuple(sorted((int(a), int(b)))))
    return out


# =============================================================================
# PER-WINDOW DECOMPOSITION OVER ALL 840 CONFIGURATIONS
# =============================================================================

def window_all_configs(C: np.ndarray, perms: np.ndarray):
    """r (840,4), nu (840,4), the worst guard-1 relative error over the 840
    configurations, and the list of configurations failing any PROMPT 095
    decomposition check."""
    nq = len(perms)
    r = np.empty((nq, N_UNITS))
    nu = np.empty((nq, N_UNITS))
    sqrt_det = float(np.sqrt(max(np.linalg.det(C), 0.0)))
    g1 = 0.0
    fails = []
    for q in range(nq):
        p = perms[q]
        Cq = C[np.ix_(p, p)]
        S, nuq, dd = p95.williamson(Cq, OMEGA4)
        chk = p95.decomposition_checks(Cq, S, nuq, dd, OMEGA4)
        if not chk['ok']:
            fails.append((q, chk))
        r[q] = p95.squeeze_from_S(S)
        nu[q] = nuq
        if sqrt_det > 0:
            g1 = max(g1, abs(float(np.prod(nuq)) - sqrt_det) / sqrt_det)
    return r, nu, g1, fails


def _build_subject(subject: str):
    """One patient: r and nu for every window and configuration, plus the
    guard-1 worst case and the guard-3 failure list."""
    from threadpoolctl import threadpool_limits
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    _, _, perms = build_configurations()
    z = np.load(p2.CACHE_DIR / f'{subject}.npz', allow_pickle=True)
    covs = z['covs']
    n = len(covs)
    R = np.empty((n, N_CONFIG, N_UNITS), dtype=np.float32)
    NU = np.empty((n, N_CONFIG, N_UNITS), dtype=np.float32)
    g1 = 0.0
    fails = []
    with threadpool_limits(limits=1):
        for i in range(n):
            r, nu, g1i, f = window_all_configs(np.asarray(covs[i], float), perms)
            R[i] = r.astype(np.float32)
            NU[i] = nu.astype(np.float32)
            g1 = max(g1, g1i)
            for q, chk in f:
                fails.append(dict(patient=subject, file=str(z['src_file'][i]),
                                  start=float(z['start'][i]), config_id=int(q),
                                  **{k: v for k, v in chk.items() if k != 'ok'}))
    return dict(subject=subject, r=R, nu=NU, g1=g1, fails=fails,
                kind=np.asarray(z['kind']), seizure_id=np.asarray(z['seizure_id']),
                src_file=np.asarray(z['src_file']), start=np.asarray(z['start']))


# =============================================================================
# GUARD 2 - ORIENTATION ALGEBRA
# =============================================================================

def _nur(C, pairs):
    S, nu, dd = p95.williamson(C[np.ix_(perm_of(pairs), perm_of(pairs))], OMEGA4)
    return nu, p95.squeeze_from_S(S)


def _sign_flip(C, channels):
    s = np.ones(N_CH)
    for c in channels:
        s[c] = -1.0
    return C * np.outer(s, s)


def guard_orientation(cache_p2, matchings, draws: int = GUARD2_DRAWS):
    """(a) swapping inside all four pairs leaves nu and r unchanged;
    (b) swapping inside one pair equals flipping the sign of one channel of
        that pair;
    (c) flipping the sign of both channels of a pair changes nothing.
    On `draws` random (window, matching) combinations, to 1e-8."""
    from threadpoolctl import threadpool_limits
    rng = np.random.default_rng(crc_seed('096', 'guard2', draws))
    subjects = sorted(cache_p2)
    worst = dict(a=0.0, b=0.0, c=0.0)
    n_bad = dict(a=0, b=0, c=0)
    with threadpool_limits(limits=1):
        for _ in range(draws):
            s = subjects[rng.integers(len(subjects))]
            covs = cache_p2[s]['covs']
            C = np.asarray(covs[rng.integers(len(covs))], float)
            pairs = matchings[int(rng.integers(N_MATCHINGS))]
            i = int(rng.integers(N_UNITS))

            nu0, r0 = _nur(C, pairs)

            # (a) swap inside all four pairs
            all_sw = [(b, a) for a, b in pairs]
            nua, ra = _nur(C, all_sw)
            da = max(np.max(np.abs(nua - nu0)), np.max(np.abs(ra - r0)))

            # (b) swap inside pair i  ==  flip the sign of one channel of pair i
            one_sw = list(pairs)
            one_sw[i] = (pairs[i][1], pairs[i][0])
            nub, rb = _nur(C, one_sw)
            nuf, rf = _nur(_sign_flip(C, [pairs[i][0]]), pairs)
            db = max(np.max(np.abs(nub - nuf)), np.max(np.abs(rb - rf)))

            # (c) flip the sign of both channels of pair i
            nuc, rc = _nur(_sign_flip(C, list(pairs[i])), pairs)
            dc = max(np.max(np.abs(nuc - nu0)), np.max(np.abs(rc - r0)))

            for key, d in (('a', da), ('b', db), ('c', dc)):
                worst[key] = max(worst[key], float(d))
                if d > GUARD2_TOL:
                    n_bad[key] += 1
    ok = {k: n_bad[k] == 0 for k in 'abc'}
    return dict(draws=draws, tol=GUARD2_TOL,
                max_dev=worst, n_violations=n_bad,
                ok_a=ok['a'], ok_b=ok['b'], ok_c=ok['c'],
                ok=all(ok.values()))


# =============================================================================
# SCORING HELPERS
# =============================================================================

def auc_columns(y, S):
    """AUC of each column of S against binary y, by average ranks. Identical
    to sklearn's roc_auc_score column by column, including ties; checked
    against it once per run."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return np.full(S.shape[1], np.nan)
    R = rankdata(np.asarray(S, float), axis=0)
    return (R[y].sum(axis=0) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def check_auc_columns(y, S, n=8):
    """Max absolute difference against roc_auc_score on n columns."""
    from sklearn.metrics import roc_auc_score
    fast = auc_columns(y, S)
    cols = np.linspace(0, S.shape[1] - 1, n).astype(int)
    slow = np.array([roc_auc_score(y, S[:, c]) for c in cols])
    return float(np.max(np.abs(fast[cols] - slow)))


def kendall_w(ranks: np.ndarray):
    """Kendall's W over m raters (rows) and n items (columns), tie-corrected.
    `ranks` holds the average ranks each rater gives the items."""
    m, n = ranks.shape
    Rsum = ranks.sum(axis=0)
    S = float(np.sum((Rsum - Rsum.mean()) ** 2))
    T = 0.0
    for i in range(m):
        _, cnt = np.unique(ranks[i], return_counts=True)
        T += float(np.sum(cnt ** 3 - cnt))
    denom = m * m * (n ** 3 - n) - m * T
    return float(12.0 * S / denom) if denom > 0 else np.nan


# =============================================================================
# WRITERS
# =============================================================================

def write_csv(path, rows, fields):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_csv_gz(path, rows, fields):
    with gzip.open(path, 'wt', newline='', encoding='utf-8',
                   compresslevel=6) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# =============================================================================
# MAIN
# =============================================================================

def main() -> int:
    t_run = time.time()
    ap = argparse.ArgumentParser(description='PROMPT 096 all channel pairings')
    ap.add_argument('--subjects', type=str, default='')
    ap.add_argument('--seeds', type=str, default=','.join(map(str, SEEDS)))
    ap.add_argument('--labellings', type=str, default=','.join(LABELLINGS))
    ap.add_argument('--jobs', type=int, default=-1)
    ap.add_argument('--dry-run', action='store_true')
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

    matchings, config_rows, perms = build_configurations()
    log(f'{len(matchings)} matchings x {N_ORIENT} orientations = '
        f'{len(config_rows)} configurations')
    write_csv(OUT_DIR / 'configurations.csv', config_rows,
              ['config_id', 'matching_id', 'orientation', 'pairs', 'pairs_named'])

    tests = dict(generated=datetime.now().isoformat(timespec='seconds'),
                 expectation=('Jim 2026-11-26: "i think the complete pairings '
                              'will show some interesting latent space '
                              'dynamics, may point to more useful design"'),
                 n_matchings=len(matchings), n_orientations=N_ORIENT,
                 n_configurations=len(config_rows),
                 subjects=subjects, seeds=seeds, labellings=labellings,
                 primary_labelling=PRIMARY_LABELLING)

    # ---- GUARD 2 (independent of the main pass, so it runs first) ---------
    log('')
    log('GUARD 2: orientation algebra')
    g2 = guard_orientation(cache_p2, matchings)
    for k, name in (('a', 'swap all four pairs leaves nu, r unchanged'),
                    ('b', 'swap inside one pair == flip sign of one channel'),
                    ('c', 'flip sign of both channels changes nothing')):
        log(f"  2{k} {name}: max dev {g2['max_dev'][k]:.3e}, "
            f"violations {g2['n_violations'][k]} of {g2['draws']} -> "
            f"{'PASS' if g2[f'ok_{k}'] else 'FAIL'}")
    tests['guard2'] = g2
    if not g2['ok']:
        tests['stopped'] = 'guard 2 failed'
        (OUT_DIR / 'tests.json').write_text(json.dumps(tests, indent=1,
                                                       default=float))
        log('  GUARD 2 FAIL - stopping, nothing fitted')
        return 2

    # ---- BUILD (guards 1 and 3 are tallied inside this pass) --------------
    log('')
    log(f'decomposing {len(subjects)} patients x {N_CONFIG} configurations')
    t0 = time.time()
    from joblib import Parallel, delayed
    built = Parallel(n_jobs=args.jobs, backend='loky', verbose=0)(
        delayed(_build_subject)(s) for s in subjects)
    data = {b['subject']: b for b in built}
    n_windows = sum(len(data[s]['kind']) for s in subjects)
    log(f'decomposed {n_windows} windows in {time.time() - t0:.0f}s')

    g1_max = max(data[s]['g1'] for s in subjects)
    g1_per = {s: float(data[s]['g1']) for s in subjects}
    g1 = dict(n_windows=int(n_windows), n_configurations=N_CONFIG,
              n_decompositions=int(n_windows * N_CONFIG),
              max_rel_err=float(g1_max), tol=GUARD1_RELTOL,
              per_patient=g1_per, ok=bool(g1_max < GUARD1_RELTOL))
    log('')
    log(f"GUARD 1: prod(nu) vs sqrt(det C) over {g1['n_decompositions']} "
        f"decompositions, max relative error {g1_max:.3e} (tol {GUARD1_RELTOL:g})"
        f" -> {'PASS' if g1['ok'] else 'FAIL'}")
    tests['guard1'] = g1
    if not g1['ok']:
        tests['stopped'] = 'guard 1 failed'
        (OUT_DIR / 'tests.json').write_text(json.dumps(tests, indent=1,
                                                       default=float))
        log('  GUARD 1 FAIL - stopping, nothing fitted')
        return 2

    all_fails = [f for s in subjects for f in data[s]['fails']]
    g3 = dict(n_checked=int(n_windows * N_CONFIG), n_failures=len(all_fails),
              tol=DECOMP_TOL, ok=len(all_fails) == 0)
    log(f"GUARD 3: decomposition checks, {g3['n_failures']} failures of "
        f"{g3['n_checked']} (window, configuration) pairs")
    tests['guard3'] = g3

    if args.dry_run:
        _dry_run_report(data, subjects)
        tests['dry_run'] = True
        (OUT_DIR / 'tests.json').write_text(json.dumps(tests, indent=1,
                                                       default=float))
        log(f'Dry run done in {time.time() - t_run:.0f}s')
        return 0

    rc = _analyse(data, cache_p2, subjects, seeds, labellings, matchings,
                  config_rows, perms, tests, t_run, all_fails)
    return rc


def _dry_run_report(data, subjects):
    log('')
    log('DRY RUN: min / mean / max of r_tot across the 840 configurations')
    for s in subjects:
        d = data[s]
        rtot = d['r'].astype(np.float64).sum(axis=2)     # (N, 840)
        for kind, name in ((KIND_INTER, 'interictal'), (KIND_ICTAL, 'ictal')):
            idx = np.where(d['kind'] == kind)[0][:5]
            for i in idx:
                v = rtot[i]
                log(f'  {s} {name:10s} {str(d["src_file"][i]):14s} '
                    f'start {float(d["start"][i]):8.1f}  '
                    f'min {v.min():.6f}  mean {v.mean():.6f}  max {v.max():.6f}'
                    f'  (max-min {v.max() - v.min():.6f})')


# =============================================================================
# ANALYSES
# =============================================================================

def _analyse(data, cache_p2, subjects, seeds, labellings, matchings,
             config_rows, perms, tests, t_run, all_fails):
    import pandas as pd

    if all_fails:
        write_csv(OUT_DIR / 'decomposition_failures.csv', all_fails,
                  list(all_fails[0].keys()))

    rtot = {s: data[s]['r'].astype(np.float64).sum(axis=2) for s in subjects}

    # ---- 1. WHAT DEPENDS ON THE PAIRING -----------------------------------
    log('')
    log('1: what depends on the pairing')
    inv_rows = []
    quant_summary = {}
    for s in subjects:
        d = data[s]
        q = {'r_tot': rtot[s],
             'r1': d['r'][:, :, 0].astype(np.float64),
             'nu1': d['nu'][:, :, 0].astype(np.float64),
             'nu4': d['nu'][:, :, 3].astype(np.float64)}
        for kind in (KIND_INTER, KIND_PREICTAL, KIND_ICTAL):
            sel = np.where(d['kind'] == kind)[0]
            if len(sel) == 0:
                continue
            for name, arr in q.items():
                a = arr[sel]
                m = a.mean(axis=1)
                sd = a.std(axis=1, ddof=1)
                cv = np.abs(sd / np.where(np.abs(m) > 1e-12, m, np.nan))
                inv_rows.append(dict(
                    patient=s, kind=KIND_NAME[kind], quantity=name,
                    mean_cv=round(float(np.nanmean(cv)), 6),
                    mean_mean=round(float(np.mean(m)), 6),
                    mean_sd=round(float(np.mean(sd)), 6),
                    n_windows=int(len(sel))))
    write_csv(OUT_DIR / 'invariance.csv', inv_rows,
              ['patient', 'kind', 'quantity', 'mean_cv', 'mean_mean',
               'mean_sd', 'n_windows'])
    idf = pd.DataFrame(inv_rows)
    for name in ('r_tot', 'r1', 'nu1', 'nu4'):
        sub = idf[idf.quantity == name]
        quant_summary[name] = dict(
            mean_cv=round(float(sub.mean_cv.mean()), 6),
            mean_cv_min=round(float(sub.mean_cv.min()), 6),
            mean_cv_max=round(float(sub.mean_cv.max()), 6),
            mean_value=round(float(sub.mean_mean.mean()), 6))
        log(f'  {name:6s} mean CV over patients and kinds '
            f'{quant_summary[name]["mean_cv"]:.4f} '
            f'[{quant_summary[name]["mean_cv_min"]:.4f}, '
            f'{quant_summary[name]["mean_cv_max"]:.4f}], '
            f'mean value {quant_summary[name]["mean_value"]:.4f}')
    tests['invariance'] = quant_summary

    # ---- 2. CLASS CONTRAST PER CONFIGURATION ------------------------------
    log('')
    log('2: class contrast per configuration (point AUCs, no bootstrap)')
    auc_rows = []
    A = {}          # (labelling, seed) -> (n_patients, 840) raw AUC
    auc_check = None
    for lab in labellings:
        for seed in seeds:
            M = np.full((len(subjects), N_CONFIG), np.nan)
            for pi, s in enumerate(subjects):
                idx, y = p2.select_windows(cache_p2[s], lab, seed)
                S = rtot[s][idx]
                if auc_check is None:
                    auc_check = check_auc_columns(y, S)
                a = auc_columns(y, S)
                M[pi] = a
                orc = np.maximum(a, 1.0 - a)
                for q in range(N_CONFIG):
                    auc_rows.append(dict(config_id=q, patient=s, labelling=lab,
                                         seed=seed, auc=round(float(a[q]), 6),
                                         auc_oracle=round(float(orc[q]), 6)))
            A[(lab, seed)] = M
        log(f'  {lab}: {len(seeds)} seeds done')
    log(f'  vectorised AUC vs roc_auc_score, max difference {auc_check:.2e}')
    tests['auc_implementation_max_diff'] = float(auc_check)
    write_csv_gz(OUT_DIR / 'matching_auc.csv.gz', auc_rows,
                 ['config_id', 'patient', 'labelling', 'seed', 'auc',
                  'auc_oracle'])
    log(f'  matching_auc.csv.gz: {len(auc_rows)} rows')

    lab0 = PRIMARY_LABELLING if PRIMARY_LABELLING in labellings else labellings[0]
    stack = np.stack([A[(lab0, sd)] for sd in seeds])      # (seeds, patients, 840)
    per_patient = stack.mean(axis=0)                        # (patients, 840)
    mean_auc = per_patient.mean(axis=0)
    sd_auc = per_patient.std(axis=0, ddof=1)
    order = np.argsort(-mean_auc)
    rank = np.empty(N_CONFIG, int)
    rank[order] = np.arange(1, N_CONFIG + 1)
    rank_rows = [dict(config_id=q, matching_id=config_rows[q]['matching_id'],
                      orientation=config_rows[q]['orientation'],
                      mean_auc=round(float(mean_auc[q]), 6),
                      sd_over_patients=round(float(sd_auc[q]), 6),
                      rank=int(rank[q])) for q in range(N_CONFIG)]
    write_csv(OUT_DIR / 'matching_rank.csv', rank_rows,
              ['config_id', 'matching_id', 'orientation', 'mean_auc',
               'sd_over_patients', 'rank'])

    best_per_matching = np.array([
        mean_auc[m * N_ORIENT:(m + 1) * N_ORIENT].max()
        for m in range(N_MATCHINGS)])
    log(f'  mean AUC over 840 configurations: {mean_auc.mean():.4f} '
        f'[{mean_auc.min():.4f}, {mean_auc.max():.4f}], '
        f'SD over configurations {mean_auc.std(ddof=1):.4f}')
    log(f'  best orientation of each matching: mean {best_per_matching.mean():.4f} '
        f'[{best_per_matching.min():.4f}, {best_per_matching.max():.4f}]')

    from scipy.stats import rankdata
    ranks_by_patient = np.vstack([rankdata(-per_patient[i])
                                  for i in range(len(subjects))])
    W = kendall_w(ranks_by_patient)
    log(f"  Kendall's W over {len(subjects)} patients on the 840-configuration "
        f'ranking: {W:.4f}')

    tests['analysis2'] = dict(
        labelling=lab0, n_configurations=N_CONFIG,
        mean_auc_over_configs=round(float(mean_auc.mean()), 6),
        min_mean_auc=round(float(mean_auc.min()), 6),
        max_mean_auc=round(float(mean_auc.max()), 6),
        sd_over_configs=round(float(mean_auc.std(ddof=1)), 6),
        best_config_id=int(order[0]),
        best_config_pairs=config_rows[int(order[0])]['pairs_named'],
        worst_config_id=int(order[-1]),
        best_orientation_per_matching_mean=round(float(best_per_matching.mean()), 6),
        kendall_w=round(float(W), 6), lda_bar_reference=LDA_BAR)

    # ---- held-out selection ------------------------------------------------
    log('')
    log('2b: held-out selection')
    sel_rows = []
    for lab in labellings:
        for seed in seeds:
            M = A[(lab, seed)]
            for fi, s in enumerate(subjects):
                tr = [i for i in range(len(subjects)) if i != fi]
                t = np.nanmean(M[tr], axis=0)
                sign = np.where(t >= 0.5, 1.0, -1.0)
                score = np.maximum(t, 1.0 - t)
                qstar = int(np.nanargmax(score))
                te = M[fi]
                te_signed = np.where(sign > 0, te, 1.0 - te)
                rng = np.random.default_rng(
                    crc_seed('096', 'random', lab, seed, s))
                draws = rng.integers(0, N_CONFIG, N_RANDOM_DRAWS)
                sel_rows.append(dict(
                    fold=s, labelling=lab, seed=seed, chosen_config=qstar,
                    sign=int(sign[qstar]),
                    auc_chosen=round(float(te_signed[qstar]), 6),
                    auc_mean_all=round(float(np.nanmean(te_signed)), 6),
                    auc_random=round(float(np.nanmean(te_signed[draws])), 6),
                    auc_chosen_raw=round(float(te[qstar]), 6),
                    auc_mean_all_raw=round(float(np.nanmean(te)), 6),
                    train_mean_auc=round(float(t[qstar]), 6)))
    write_csv(OUT_DIR / 'heldout_selection.csv', sel_rows,
              ['fold', 'labelling', 'seed', 'chosen_config', 'sign',
               'auc_chosen', 'auc_mean_all', 'auc_random', 'auc_chosen_raw',
               'auc_mean_all_raw', 'train_mean_auc'])
    sdf = pd.DataFrame(sel_rows)
    heldout = {}
    for lab in labellings:
        d = sdf[sdf.labelling == lab]
        per_fold = d.groupby('fold')[['auc_chosen', 'auc_mean_all',
                                      'auc_random']].mean()
        heldout[lab] = dict(
            mean_chosen=round(float(per_fold.auc_chosen.mean()), 6),
            sd_chosen=round(float(per_fold.auc_chosen.std(ddof=1)), 6),
            mean_all=round(float(per_fold.auc_mean_all.mean()), 6),
            mean_random=round(float(per_fold.auc_random.mean()), 6),
            diff_chosen_minus_all=round(float(
                (per_fold.auc_chosen - per_fold.auc_mean_all).mean()), 6),
            diff_chosen_minus_random=round(float(
                (per_fold.auc_chosen - per_fold.auc_random).mean()), 6),
            n_distinct_chosen=int(d.chosen_config.nunique()),
            n_folds=int(per_fold.shape[0]))
        log(f'  {lab}: chosen {heldout[lab]["mean_chosen"]:.4f} vs '
            f'all-840 mean {heldout[lab]["mean_all"]:.4f} vs random '
            f'{heldout[lab]["mean_random"]:.4f}; '
            f'{heldout[lab]["n_distinct_chosen"]} distinct configurations chosen'
            f' (LDA bar {LDA_BAR} for reference)')
    tests['heldout'] = heldout

    # ---- 3. MOVEMENT THROUGH A SEIZURE ------------------------------------
    log('')
    log('3: movement through a seizure')
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    feats, meta = [], []
    for s in subjects:
        d = data[s]
        idx, _ = p2.select_windows(cache_p2[s], 'original', 0)
        F = np.concatenate([d['r'][idx].reshape(len(idx), -1),
                            np.log(np.maximum(d['nu'][idx], 1e-30)
                                   ).reshape(len(idx), -1)], axis=1)
        feats.append(F.astype(np.float64))
        for j, i in enumerate(idx):
            meta.append(dict(patient=s, row=len(meta), kind=int(d['kind'][i]),
                             seizure_id=int(d['seizure_id'][i]),
                             start=float(d['start'][i]),
                             src_file=str(d['src_file'][i])))
    X = np.vstack(feats)
    log(f'  PCA on {X.shape[0]} selected windows x {X.shape[1]} features '
        f'(4 r_k + 4 log nu_k over {N_CONFIG} configurations)')
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    pca = PCA(n_components=min(X.shape) - 1, svd_solver='full')
    Z = pca.fit_transform(Xs)
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    n95 = int(np.searchsorted(cum, PCA_TARGET) + 1)
    eff_rank = int(np.sum(pca.explained_variance_ > 1e-9 * pca.explained_variance_[0]))
    write_csv(OUT_DIR / 'pca_spectrum.csv',
              [dict(component=i + 1,
                    explained_variance=round(float(pca.explained_variance_[i]), 8),
                    explained_variance_ratio=round(float(evr[i]), 8),
                    cumulative=round(float(cum[i]), 8))
               for i in range(len(evr))],
              ['component', 'explained_variance', 'explained_variance_ratio',
               'cumulative'])
    log(f'  components for {PCA_TARGET:.0%} of the variance: {n95}')
    log(f'  numerical rank (> 1e-9 of the leading eigenvalue): {eff_rank}; '
        f'the 8x8 correlation matrix has {MAX_FREE_ENTRIES} free entries')
    log('  explained variance ratio, first 10: '
        + ' '.join(f'{v:.4f}' for v in evr[:10]))
    tests['pca'] = dict(
        n_samples=int(X.shape[0]), n_features=int(X.shape[1]),
        n_components_95=n95, numerical_rank=eff_rank,
        free_entries_of_correlation_matrix=MAX_FREE_ENTRIES,
        evr_first_10=[round(float(v), 6) for v in evr[:10]],
        cumulative_first_10=[round(float(v), 6) for v in cum[:10]])

    mdf = pd.DataFrame(meta)
    mdf['pc1'], mdf['pc2'], mdf['pc3'] = Z[:, 0], Z[:, 1], Z[:, 2]
    paths = []
    for (s, sid), g in mdf[mdf.kind != KIND_INTER].groupby(['patient',
                                                            'seizure_id']):
        if sid < 0:
            continue
        pre = g[g.kind == KIND_PREICTAL].sort_values('start')
        ict = g[g.kind == KIND_ICTAL].sort_values('start')
        for k, (_, row) in enumerate(pre.iterrows()):
            paths.append(dict(patient=s, seizure_id=int(sid),
                              offset=k - len(pre), kind='preictal',
                              pc1=row.pc1, pc2=row.pc2, pc3=row.pc3))
        for k, (_, row) in enumerate(ict.iterrows()):
            paths.append(dict(patient=s, seizure_id=int(sid), offset=k,
                              kind='ictal', pc1=row.pc1, pc2=row.pc2,
                              pc3=row.pc3))
    pdf = pd.DataFrame(paths)
    cov = pdf.groupby('offset').size()
    log('  tiles per offset (offset 0 = first ictal tile): '
        + ' '.join(f'{o}:{int(n)}' for o, n in cov.items() if -5 <= o <= 5))
    tests['onset_paths'] = dict(
        n_seizure_paths=int(pdf.groupby(['patient', 'seizure_id']).ngroups),
        coverage={int(o): int(n) for o, n in cov.items()})

    # ---- 4. WHICH PAIRS MATTER --------------------------------------------
    log('')
    log('4: which pairs matter')
    pair_to_configs = {}
    for q, row in enumerate(config_rows):
        for pr in unordered_pairs_of_config(row['pairs']):
            pair_to_configs.setdefault(pr, []).append(q)
    assert len(pair_to_configs) == MAX_FREE_ENTRIES, len(pair_to_configs)
    for pr, qs in pair_to_configs.items():
        assert len(qs) == 120, (pr, len(qs))

    per_pair = {}
    for s in subjects:
        d = data[s]
        ict = np.where(d['kind'] == KIND_ICTAL)[0]
        itc = np.where(d['kind'] == KIND_INTER)[0]
        if len(ict) == 0 or len(itc) == 0:
            continue
        diff_by_config = rtot[s][ict].mean(axis=0) - rtot[s][itc].mean(axis=0)
        for pr, qs in pair_to_configs.items():
            per_pair.setdefault(pr, []).append(float(diff_by_config[qs].mean()))
    pair_rows = []
    for (i, j), vals in sorted(per_pair.items()):
        pair_rows.append(dict(ch_a=QUANTUM_CHANNELS[i], ch_b=QUANTUM_CHANNELS[j],
                              idx_a=i, idx_b=j,
                              mean_diff=round(float(np.mean(vals)), 6),
                              sd_over_patients=round(float(np.std(vals, ddof=1)), 6),
                              n_patients=len(vals)))
    write_csv(OUT_DIR / 'pair_contrast.csv', pair_rows,
              ['ch_a', 'ch_b', 'mean_diff', 'sd_over_patients', 'idx_a',
               'idx_b', 'n_patients'])
    top = sorted(pair_rows, key=lambda r: -r['mean_diff'])[:5]
    bot = sorted(pair_rows, key=lambda r: r['mean_diff'])[:5]
    for r in top:
        log(f"  + {r['ch_a']:7s} {r['ch_b']:7s} {r['mean_diff']:+.5f} "
            f"(SD over patients {r['sd_over_patients']:.5f})")
    for r in bot:
        log(f"  - {r['ch_a']:7s} {r['ch_b']:7s} {r['mean_diff']:+.5f} "
            f"(SD over patients {r['sd_over_patients']:.5f})")
    tests['pair_contrast'] = dict(
        top5=[dict(pair=f"{r['ch_a']}/{r['ch_b']}", mean_diff=r['mean_diff'])
              for r in top],
        bottom5=[dict(pair=f"{r['ch_a']}/{r['ch_b']}", mean_diff=r['mean_diff'])
                 for r in bot])

    # ---- OUTPUT ------------------------------------------------------------
    log('')
    log('writing the per-window array and the figures')
    np.savez(
        OUT_DIR / 'window_matching.npz',
        r=np.concatenate([data[s]['r'] for s in subjects]),
        nu=np.concatenate([data[s]['nu'] for s in subjects]),
        patient=np.concatenate([np.full(len(data[s]['kind']), s)
                                for s in subjects]),
        # 'file' is reserved by np.savez's own signature, so this key keeps
        # the P2REV-02 / PROMPT 095 cache name instead (see Deviations).
        src_file=np.concatenate([data[s]['src_file'] for s in subjects]),
        start=np.concatenate([data[s]['start'] for s in subjects]),
        kind=np.concatenate([data[s]['kind'] for s in subjects]),
        seizure_id=np.concatenate([data[s]['seizure_id'] for s in subjects]))

    make_figures(mean_auc, best_per_matching, pdf, pair_rows, evr, subjects)

    runtime = time.time() - t_run
    tests['runtime_s'] = round(runtime, 1)
    (OUT_DIR / 'tests.json').write_text(json.dumps(tests, indent=1,
                                                   default=float))
    write_summary(tests, rank_rows, config_rows, idf, sdf, pair_rows, evr,
                  subjects, seeds, lab0, mean_auc, best_per_matching, W)
    log('')
    log(f'Done in {runtime:.0f}s. Outputs in {OUT_DIR}')
    return 0


# =============================================================================
# FIGURES
# =============================================================================

def make_figures(mean_auc, best_per_matching, pdf, pair_rows, evr, subjects):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    C = {'interictal': '#0072B2', 'preictal': '#E69F00', 'ictal': '#D55E00'}

    # ---- matching_auc_ranked ----------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(np.arange(1, N_CONFIG + 1), np.sort(mean_auc)[::-1],
                 color='#0072B2', lw=1.2)
    axes[0].axhline(0.5, color='#666666', lw=0.6, ls=':')
    axes[0].axhline(LDA_BAR, color='#999999', lw=0.8, ls='--',
                    label=f'tangent-space LDA bar ({LDA_BAR}, reference)')
    axes[0].set_xlabel('configuration, rank order')
    axes[0].set_ylabel('mean AUC over patients')
    axes[0].set_title('840 configurations')
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(np.arange(1, N_MATCHINGS + 1),
                 np.sort(best_per_matching)[::-1], color='#D55E00', lw=1.2,
                 marker='o', ms=2.5)
    axes[1].axhline(0.5, color='#666666', lw=0.6, ls=':')
    axes[1].axhline(LDA_BAR, color='#999999', lw=0.8, ls='--')
    axes[1].set_xlabel('matching, rank order')
    axes[1].set_ylabel('best orientation, mean AUC')
    axes[1].set_title('105 matchings, best orientation of each')
    fig.suptitle(r'PROMPT 096 - AUC of $r_{\rm tot}$ by configuration, '
                 'strict labelling')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'matching_auc_ranked.png', dpi=150)
    plt.close(fig)

    # ---- onset_paths -------------------------------------------------------
    keep = pdf.groupby('offset').size()
    offs = sorted(o for o, n in keep.items() if n >= 5 and -6 <= o <= 8)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, pc in zip(axes[:3], ['pc1', 'pc2', 'pc3']):
        per_pat = pdf[pdf.offset.isin(offs)].groupby(
            ['patient', 'offset'])[pc].mean().reset_index()
        m = per_pat.groupby('offset')[pc].mean()
        sd = per_pat.groupby('offset')[pc].std(ddof=1)
        ax.fill_between(m.index, m - sd, m + sd, color='#0072B2', alpha=0.18,
                        lw=0)
        ax.plot(m.index, m.values, color='#0072B2', lw=1.6, marker='o', ms=3.5)
        ax.axvline(-0.5, color='#D55E00', lw=0.9, ls='--')
        ax.axhline(0, color='#666666', lw=0.6)
        ax.set_xlabel('tile offset from onset (20 s tiles)')
        ax.set_ylabel(pc.upper())
    per_pat = pdf[pdf.offset.isin(offs)].groupby(
        ['patient', 'offset'])[['pc1', 'pc2']].mean().reset_index()
    mm = per_pat.groupby('offset')[['pc1', 'pc2']].mean()
    axes[3].plot(mm.pc1.values, mm.pc2.values, color='#666666', lw=1.0,
                 zorder=1)
    for o in mm.index:
        axes[3].scatter(mm.pc1[o], mm.pc2[o], s=40, zorder=3,
                        color=C['preictal'] if o < 0 else C['ictal'])
        axes[3].annotate(str(o), (mm.pc1[o], mm.pc2[o]), fontsize=7,
                         xytext=(3, 3), textcoords='offset points')
    axes[3].set_xlabel('PC1')
    axes[3].set_ylabel('PC2')
    axes[3].set_title('mean path, labelled by offset')
    fig.suptitle('PROMPT 096 - mean path aligned to onset, '
                 'patient-level spread (SD over patient means)')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'onset_paths.png', dpi=150)
    plt.close(fig)

    # ---- onset_paths_by_patient -------------------------------------------
    pats = [s for s in subjects if s in set(pdf.patient)]
    ncol = 6
    nrow = int(np.ceil(len(pats) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.5 * ncol, 2.4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, s in zip(axes, pats):
        g = pdf[(pdf.patient == s) & (pdf.offset.isin(offs))]
        if len(g) == 0:
            ax.axis('off')
            continue
        mm = g.groupby('offset')[['pc1', 'pc2']].mean()
        ax.plot(mm.pc1.values, mm.pc2.values, color='#999999', lw=0.9, zorder=1)
        ax.scatter(mm.pc1.values, mm.pc2.values, s=16, zorder=3,
                   c=[C['preictal'] if o < 0 else C['ictal'] for o in mm.index])
        ax.set_title(s, fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in axes[len(pats):]:
        ax.axis('off')
    fig.suptitle('PROMPT 096 - mean path in PC1-PC2 per patient '
                 '(orange preictal, red ictal)')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'onset_paths_by_patient.png', dpi=150)
    plt.close(fig)

    # ---- pair_contrast -----------------------------------------------------
    Mm = np.full((N_CH, N_CH), np.nan)
    Ms = np.full((N_CH, N_CH), np.nan)
    for r in pair_rows:
        i, j = r['idx_a'], r['idx_b']
        Mm[i, j] = Mm[j, i] = r['mean_diff']
        Ms[i, j] = Ms[j, i] = r['sd_over_patients']
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    for ax, M, name, cmap in ((axes[0], Mm,
                               r'ictal $-$ interictal mean $r_{\rm tot}$',
                               'RdBu_r'),
                              (axes[1], Ms, 'SD over patients', 'viridis')):
        v = np.nanmax(np.abs(M))
        im = ax.imshow(M, cmap=cmap,
                       vmin=-v if cmap == 'RdBu_r' else 0,
                       vmax=v)
        ax.set_xticks(range(N_CH))
        ax.set_yticks(range(N_CH))
        ax.set_xticklabels(QUANTUM_CHANNELS, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(QUANTUM_CHANNELS, fontsize=8)
        ax.set_title(name, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle('PROMPT 096 - each channel pair, averaged over the 120 '
                 'configurations that contain it')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'pair_contrast.png', dpi=150)
    plt.close(fig)


# =============================================================================
# SUMMARY
# =============================================================================

def write_summary(tests, rank_rows, config_rows, idf, sdf, pair_rows, evr,
                  subjects, seeds, lab0, mean_auc, best_per_matching, W):
    L = []
    A = L.append
    A('# PROMPT 096 - All channel pairings: noise levels and squeezes '
      'of the 8x8 covariance')
    A('')
    A(f'**Generated:** {datetime.now():%Y-%m-%d}')
    A('**Script:** `scripts/prompt096_all_pairings.py`')
    A('**Depends on:** P2REV-02 (cached covariances, sampling); '
      'PROMPT 095 (the decomposition routine and its checks)')
    A('')
    A('Eight channels split into four two-variable units. There are 105 ways '
      'to do it, and within a pair the order matters, which gives 840 '
      'configurations. With')
    A('')
    A(r'$$\Omega = \begin{pmatrix} 0 & I_4 \\ -I_4 & 0 \end{pmatrix}, '
      r'\qquad C_q = S\,D\,S^{\mathsf T}, \qquad '
      r'D = \operatorname{diag}(\nu_1,\dots,\nu_4,\nu_1,\dots,\nu_4), '
      r'\qquad S^{\mathsf T}\Omega S = \Omega$$')
    A('')
    A(r'the squeezes are $r_k = \log\sigma_k(S)$ and '
      r'$r_{\text{tot}} = \sum_k r_k$. Every cached window of the 22 patients '
      'is decomposed under every configuration.')
    A('')
    A('Exploratory: there is nothing pre-declared here, so there are no '
      'Verdict lines.')
    A('')
    A('Note on scale: the cached covariances are correlation matrices with '
      r'unit diagonal. For one pair of channels taken alone with correlation '
      r'$c$ the squeeze is $\tfrac12\operatorname{artanh}(c)$, so pair-by-pair '
      'values would only restate the correlations. The joint four-unit '
      'decomposition used here is not that.')
    A('')
    A('---')
    A('')
    A('## Guards')
    A('')
    g1, g2, g3 = tests['guard1'], tests['guard2'], tests['guard3']
    A(f"**Guard 1 - the invariant.** $\\prod_k \\nu_k = \\sqrt{{\\det C}}$ over "
      f"{g1['n_decompositions']} (window, configuration) decompositions: max "
      f"relative error {g1['max_rel_err']:.3e}, tolerance {g1['tol']:g}.")
    A('')
    A(f"**Guard 2 - orientation algebra**, {g2['draws']} random "
      f"(window, matching) combinations, tolerance {g2['tol']:g}:")
    A('')
    A('| part | statement | max deviation | violations |')
    A('|---|---|---|---|')
    A(f"| a | swapping inside all four pairs leaves $\\nu_k$ and $r_k$ "
      f"unchanged | {g2['max_dev']['a']:.3e} | {g2['n_violations']['a']} |")
    A(f"| b | swapping inside one pair equals flipping the sign of one "
      f"channel of that pair | {g2['max_dev']['b']:.3e} | "
      f"{g2['n_violations']['b']} |")
    A(f"| c | flipping the sign of both channels of a pair changes nothing "
      f"| {g2['max_dev']['c']:.3e} | {g2['n_violations']['c']} |")
    A('')
    A(f"**Guard 3 - the PROMPT 095 decomposition checks.** "
      f"{g3['n_failures']} failures of {g3['n_checked']} "
      f"(window, configuration) pairs at tolerance {g3['tol']:g}.")
    A('')
    A('## 1. What depends on the pairing')
    A('')
    A('Per window, across the 840 configurations, averaged over windows, '
      'kinds and patients:')
    A('')
    A('| quantity | mean CV | range of patient-kind mean CV | mean value |')
    A('|---|---|---|---|')
    for name in ('r_tot', 'r1', 'nu1', 'nu4'):
        q = tests['invariance'][name]
        A(f"| {name} | {q['mean_cv']:.4f} | {q['mean_cv_min']:.4f} to "
          f"{q['mean_cv_max']:.4f} | {q['mean_value']:.4f} |")
    A('')
    A('## 2. Class contrast per configuration')
    A('')
    a2 = tests['analysis2']
    A(f"AUC of $r_{{\\rm tot}}$ with no fitting, {lab0} labelling, "
      f"{len(seeds)} seeds, point AUCs only. Mean over patients: "
      f"{a2['mean_auc_over_configs']:.4f} across the 840 configurations, "
      f"range {a2['min_mean_auc']:.4f} to {a2['max_mean_auc']:.4f}, SD over "
      f"configurations {a2['sd_over_configs']:.4f}.")
    A('')
    A(f"Best orientation of each of the 105 matchings: mean "
      f"{a2['best_orientation_per_matching_mean']:.4f}.")
    A('')
    A(f"Kendall's $W$ over the {len(subjects)} patients on the "
      f"840-configuration ranking: **{W:.4f}**.")
    A('')
    A('![AUC by configuration](figures/matching_auc_ranked.png)')
    A('')
    A('Top five configurations by mean AUC:')
    A('')
    A('| rank | config_id | matching | orientation | pairs | mean AUC | SD over patients |')
    A('|---|---|---|---|---|---|---|')
    srt = sorted(rank_rows, key=lambda r: r['rank'])
    for r in srt[:5]:
        A(f"| {r['rank']} | {r['config_id']} | {r['matching_id']} | "
          f"{r['orientation']} | {config_rows[r['config_id']]['pairs_named']} "
          f"| {r['mean_auc']:.4f} | {r['sd_over_patients']:.4f} |")
    A('')
    A('Bottom five:')
    A('')
    A('| rank | config_id | matching | orientation | pairs | mean AUC | SD over patients |')
    A('|---|---|---|---|---|---|---|')
    for r in srt[-5:]:
        A(f"| {r['rank']} | {r['config_id']} | {r['matching_id']} | "
          f"{r['orientation']} | {config_rows[r['config_id']]['pairs_named']} "
          f"| {r['mean_auc']:.4f} | {r['sd_over_patients']:.4f} |")
    A('')
    A('### Held-out selection')
    A('')
    A('| labelling | chosen on 21 training patients | mean over all 840 | '
      'random configuration (100 draws) | chosen - all | distinct configurations chosen |')
    A('|---|---|---|---|---|---|')
    for lab, h in tests['heldout'].items():
        A(f"| {lab} | {h['mean_chosen']:.4f} | {h['mean_all']:.4f} | "
          f"{h['mean_random']:.4f} | {h['diff_chosen_minus_all']:+.4f} | "
          f"{h['n_distinct_chosen']} |")
    A('')
    A(f'The tangent-space LDA bar is {LDA_BAR}, printed for reference only.')
    A('')
    A('## 3. Movement through a seizure')
    A('')
    pc = tests['pca']
    A(f"PCA on {pc['n_samples']} selected windows by {pc['n_features']} "
      f"features (four $r_k$ and four $\\log\\nu_k$ for all 840 "
      f"configurations). Components for 95 % of the variance: "
      f"**{pc['n_components_95']}**. Numerical rank: {pc['numerical_rank']}. "
      f"The 8x8 correlation matrix has {pc['free_entries_of_correlation_matrix']} "
      f"free entries.")
    A('')
    A('Explained variance ratio, first ten: '
      + ', '.join(f'{v:.4f}' for v in pc['evr_first_10']) + '.')
    A('')
    A('![onset paths](figures/onset_paths.png)')
    A('')
    A('![onset paths by patient](figures/onset_paths_by_patient.png)')
    A('')
    A('## 4. Which pairs matter')
    A('')
    A('Each of the 28 channel pairs appears in 15 matchings, so in 120 '
      'configurations. Mean over those 120 and over patients of '
      '(ictal mean $r_{\\rm tot}$ minus interictal mean $r_{\\rm tot}$).')
    A('')
    A('| channel a | channel b | mean difference | SD over patients |')
    A('|---|---|---|---|')
    for r in sorted(pair_rows, key=lambda r: -r['mean_diff'])[:5]:
        A(f"| {r['ch_a']} | {r['ch_b']} | {r['mean_diff']:+.5f} | "
          f"{r['sd_over_patients']:.5f} |")
    A('| ... | | | |')
    for r in sorted(pair_rows, key=lambda r: r['mean_diff'])[:5][::-1]:
        A(f"| {r['ch_a']} | {r['ch_b']} | {r['mean_diff']:+.5f} | "
          f"{r['sd_over_patients']:.5f} |")
    A('')
    A('![pair contrast](figures/pair_contrast.png)')
    A('')
    A(f"Runtime {tests['runtime_s']:.0f} s.")
    A('')
    (OUT_DIR / 'SUMMARY.md').write_text('\n'.join(L), encoding='utf-8')


if __name__ == '__main__':
    raise SystemExit(main())
