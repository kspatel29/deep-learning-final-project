#!/usr/bin/env python
"""DECORRELATED-FAMILY ENSEMBLE for ROGII TVT (per-row, full-773, honest CV).

Stacks the GR-matching-PF family {base, dip, T^L} with the structure-only
GR-free family {grfree_surf, grfree_med, grfree_line} (and grid-HMM if present)
via per-row non-negative least squares fit under GroupKFold(by well).

Reports, all full-773 pooled:
  * standalone pooled RMSE of every predictor,
  * per-row signed-error correlation matrix (pooled + tail) -- decorrelation,
  * honest GroupKFold NNLS blend vs a matched uniform-weight NO-INFO control,
  * per-well ORACLE ceiling for family subsets.

Leakage discipline: base/dip/T^L are already OOF; grfree is leave-one-well-out
(inherently OOF); the BLEND WEIGHTS are themselves fit OOF via GroupKFold so no
row scores itself. Truth used only for scoring/oracle.
"""
from __future__ import annotations
import argparse, numpy as np
from scipy.optimize import nnls
from sklearn.model_selection import GroupKFold

TAIL_THRESH = 15.0


def rmse(e):
    return float(np.sqrt(np.mean(np.asarray(e, float) ** 2)))


def pooled_rmse(pred, truth):
    return rmse(pred - truth)


def load_all(dip_p, tl_p, grfree_p, gridhmm_p=''):
    dip = np.load(dip_p, allow_pickle=True)
    tl = np.load(tl_p, allow_pickle=True)
    did = dip['id'].astype(str)
    tid = tl['id'].astype(str)
    assert np.array_equal(did, tid), 'dip/tl not row aligned'
    truth = dip['truth'].astype(float)
    assert np.allclose(truth, tl['true_tvt'].astype(float), atol=1e-6)
    cols = {
        'base': dip['pred_base'].astype(float),
        'dip': dip['pred_dip'].astype(float),
        'tl': tl['tl_oof'].astype(float),
    }
    well = dip['well'].astype(str)

    # ---- join grfree by id ----
    gf = np.load(grfree_p, allow_pickle=True)
    gid = gf['id'].astype(str)
    pos = {i: k for k, i in enumerate(gid)}
    idx = np.array([pos.get(i, -1) for i in did])
    miss = int((idx < 0).sum())
    print('[grfree join] matched %d/%d rows (missing %d)' % ((idx >= 0).sum(), len(did), miss))
    for key in ('grfree_surf', 'grfree_med', 'grfree_line'):
        v = gf[key].astype(float)
        col = np.where(idx >= 0, v[idx.clip(min=0)], np.nan)
        # any missing/nan row -> fall back to base (keeps predictor dense, honest)
        bad = ~np.isfinite(col)
        col[bad] = cols['base'][bad]
        cols[key] = col
    # sanity: grfree truth agrees where matched
    gtr = gf['truth'].astype(float)
    ok = idx >= 0
    assert np.allclose(gtr[idx[ok]], truth[ok], atol=1e-5), 'grfree truth mismatch'

    if gridhmm_p:
        try:
            gh = np.load(gridhmm_p, allow_pickle=True)
            ghid = gh['id'].astype(str)
            gpos = {i: k for k, i in enumerate(ghid)}
            gidx = np.array([gpos.get(i, -1) for i in did])
            print('[gridhmm join] matched %d/%d rows' % ((gidx >= 0).sum(), len(did)))
            for src, dst in (('pred_m0', 'gh_m0'), ('pred_m2', 'gh_m2')):
                v = gh[src].astype(float)
                col = np.where(gidx >= 0, v[gidx.clip(min=0)], np.nan)
                bad = ~np.isfinite(col)
                col[bad] = cols['base'][bad]
                cols[dst] = col
        except Exception as e:
            print('[gridhmm] skipped: %r' % e)
    return cols, truth, well


def per_well_rmse(pred, truth, well):
    order = np.argsort(well, kind='stable')
    w = well[order]; e2 = (pred - truth)[order] ** 2
    bnd = np.concatenate([[0], np.nonzero(w[1:] != w[:-1])[0] + 1, [len(w)]])
    ids, rm = [], []
    for i in range(len(bnd) - 1):
        sl = slice(bnd[i], bnd[i + 1])
        ids.append(w[sl][0]); rm.append(np.sqrt(e2[sl].mean()))
    return np.array(ids), np.array(rm)


def groupkfold_nnls(cols, truth, well, names, n_splits=5):
    A = np.column_stack([cols[n] for n in names])
    y = truth
    gkf = GroupKFold(n_splits=n_splits)
    blend = np.full(len(y), np.nan)
    unis = np.full(len(y), np.nan)
    wsum = np.zeros(len(names))
    for tr, te in gkf.split(A, y, groups=well):
        w, _ = nnls(A[tr], y[tr])
        blend[te] = A[te] @ w
        unis[te] = A[te].mean(axis=1)   # uniform no-info control (same predictors)
        wsum += w
    return blend, unis, wsum / n_splits


def oracle_perwell(cols, truth, well, names):
    """per-well pick of the single best family (min SSE) -> pooled RMSE ceiling."""
    order = np.argsort(well, kind='stable')
    w = well[order]; t = truth[order]
    P = {n: cols[n][order] for n in names}
    bnd = np.concatenate([[0], np.nonzero(w[1:] != w[:-1])[0] + 1, [len(w)]])
    sse = 0.0; n = 0
    for i in range(len(bnd) - 1):
        sl = slice(bnd[i], bnd[i + 1])
        best = min(np.sum((P[nm][sl] - t[sl]) ** 2) for nm in names)
        sse += best; n += (sl.stop - sl.start)
    return float(np.sqrt(sse / n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dip', default='/home/hice1/kpatel3009/scratch/rogii/learned/dip_perrow_full.npz')
    ap.add_argument('--tl', default='/home/hice1/kpatel3009/scratch/rogii/learned/full/learned_track_oof.npz')
    ap.add_argument('--grfree', default='/home/hice1/kpatel3009/scratch/rogii/repro/grfree_full_perrow.npz')
    ap.add_argument('--gridhmm', default='')
    args = ap.parse_args()

    cols, truth, well = load_all(args.dip, args.tl, args.grfree, args.gridhmm)
    names_all = list(cols.keys())
    n = len(truth)
    print('\n=== STANDALONE pooled RMSE  (n_rows=%d, n_wells=%d) ===' % (n, len(np.unique(well))))
    for nm in names_all:
        print('  %-12s %8.4f' % (nm, pooled_rmse(cols[nm], truth)))

    # ---- tail rows: wells whose BASE per-well rmse > 15 ----
    wid, brm = per_well_rmse(cols['base'], truth, well)
    tail_wells = set(wid[brm > TAIL_THRESH])
    tail = np.array([w in tail_wells for w in well])
    print('\ntail wells (base per-well rmse>15): %d ; tail rows: %d (%.1f%%)'
          % (len(tail_wells), tail.sum(), 100 * tail.mean()))

    # ---- signed-error correlation matrix (pooled + tail) ----
    err = {nm: cols[nm] - truth for nm in names_all}
    print('\n=== rho(err_i, err_base) and rho(err_i, err_dip)   [pooled | tail] ===')
    for nm in names_all:
        rp_b = np.corrcoef(err[nm], err['base'])[0, 1]
        rt_b = np.corrcoef(err[nm][tail], err['base'][tail])[0, 1]
        rp_d = np.corrcoef(err[nm], err['dip'])[0, 1]
        rt_d = np.corrcoef(err[nm][tail], err['dip'][tail])[0, 1]
        print('  %-12s vs base [%+.3f | %+.3f]   vs dip [%+.3f | %+.3f]'
              % (nm, rp_b, rt_b, rp_d, rt_d))

    # ---- honest GroupKFold NNLS blends vs uniform control ----
    subsets = {
        'S1 {base,dip,tl}': ['base', 'dip', 'tl'],
        'S2 +grfree_surf': ['base', 'dip', 'tl', 'grfree_surf'],
        'S3 +grfree(3)': ['base', 'dip', 'tl', 'grfree_surf', 'grfree_med', 'grfree_line'],
    }
    if 'gh_m0' in cols:
        subsets['S4 +gridhmm'] = ['base', 'dip', 'tl', 'grfree_surf', 'grfree_med',
                                  'grfree_line', 'gh_m0', 'gh_m2']
    print('\n=== HONEST GroupKFold(5) NNLS blend vs matched uniform control ===')
    print('  %-22s %10s %10s %10s %10s' % ('subset', 'blend', 'uniform', 'gain', 'tail_blend'))
    best = None
    for lab, names in subsets.items():
        blend, unis, w = groupkfold_nnls(cols, truth, well, names)
        rb = pooled_rmse(blend, truth); ru = pooled_rmse(unis, truth)
        rbt = pooled_rmse(blend[tail], truth[tail])
        print('  %-22s %10.4f %10.4f %+10.4f %10.4f'
              % (lab, rb, ru, ru - rb, rbt))
        print('       weights: ' + '  '.join('%s=%.3f' % (nm, wi) for nm, wi in zip(names, w)))
        if best is None or rb < best[1]:
            best = (lab, rb, dict(zip(names, w)))
    print('\nBEST honest blend: %s  pooled=%.4f' % (best[0], best[1]))

    # ---- oracle ceilings ----
    print('\n=== per-well ORACLE ceilings (pick best single family per well) ===')
    for lab, names in [
        ('{base,dip,tl}', ['base', 'dip', 'tl']),
        ('{base,dip,tl,grfree_surf}', ['base', 'dip', 'tl', 'grfree_surf']),
        ('{+grfree(3)}', ['base', 'dip', 'tl', 'grfree_surf', 'grfree_med', 'grfree_line']),
    ]:
        print('  %-30s %8.4f' % (lab, oracle_perwell(cols, truth, well, names)))
    if 'gh_m0' in cols:
        print('  %-30s %8.4f' % ('{ALL incl gridhmm}',
              oracle_perwell(cols, truth, well, list(cols.keys()))))


if __name__ == '__main__':
    main()
