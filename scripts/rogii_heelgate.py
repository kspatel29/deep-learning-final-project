#!/usr/bin/env python
"""FEASIBILITY of the gate: can surface QUALITY be predicted at inference?

The smoke shows surface fusion rescues tail wells (45->10) but destroys good
wells whose surface is garbage (surf_rmse 109 -> 6.2 becomes 19.8). A per-well
trust weight would capture the gain without the loss -- but ONLY if surface
quality is knowable WITHOUT truth.

LEGAL PROXY: the surface is also predictable along the VISIBLE HEEL, where
TVT_input is given. heel_misfit = RMS(surf_tvt - TVT_input) over heel rows,
after the datum c is fixed at the last heel station. If heel_misfit correlates
with the (truth-based) suffix surf_rmse, the gate is feasible.

Truth is used ONLY to compute surf_rmse for this correlation study.
"""
from __future__ import annotations
import os, sys, time, argparse
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from tvt.io import load_dataset, data_root
from rogii_dipprior import MarkerSurface


def one_well(wd, surface, R_EXCL, n_sub):
    hw = wd.features
    tvt_in = hw['TVT_input'].to_numpy(float)
    ev_idx = np.flatnonzero(~np.isfinite(tvt_in))
    kn_idx = np.flatnonzero(np.isfinite(tvt_in))
    if len(ev_idx) == 0 or len(kn_idx) < 30 or wd.tvt_true is None:
        return None
    X = hw['X'].to_numpy(float); Y = hw['Y'].to_numpy(float); Z = hw['Z'].to_numpy(float)
    ps = int(kn_idx[-1])
    wc = surface.wcode[wd.well_id]

    # subsample rows for speed
    hs = kn_idx[np.linspace(0, len(kn_idx) - 1, min(n_sub, len(kn_idx))).astype(int)]
    es = ev_idx[np.linspace(0, len(ev_idx) - 1, min(n_sub, len(ev_idx))).astype(int)]

    ps_top = surface.predict(np.array([X[ps]]), np.array([Y[ps]]), wc, exclude_radius=R_EXCL)[0]
    if not np.isfinite(ps_top):
        return None
    c = float(tvt_in[ps]) - (ps_top - Z[ps])       # datum from the KNOWN heel

    th = surface.predict(X[hs], Y[hs], wc, exclude_radius=R_EXCL)
    te = surface.predict(X[es], Y[es], wc, exclude_radius=R_EXCL)
    if np.isfinite(th).mean() < 0.5 or np.isfinite(te).mean() < 0.5:
        return None

    surf_heel = th - Z[hs] + c
    g = np.isfinite(surf_heel)
    heel_misfit = float(np.sqrt(np.nanmean((surf_heel[g] - tvt_in[hs][g]) ** 2)))

    surf_ev = te - Z[es] + c
    truth = np.asarray(wd.tvt_true, float)[es]
    g2 = np.isfinite(surf_ev)
    surf_rmse = float(np.sqrt(np.nanmean((surf_ev[g2] - truth[g2]) ** 2)))
    return dict(wid=wd.well_id, heel_misfit=heel_misfit, surf_rmse=surf_rmse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--marker', default='ASTNU')
    ap.add_argument('--exclude_radius', type=float, default=500.0)
    ap.add_argument('--n_sub', type=int, default=150)
    ap.add_argument('--jobs', type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    wells = load_dataset(data_root(), 'train')
    wells = {w: d for w, d in wells.items() if d.tvt_true is not None and d.tops is not None}
    surface = MarkerSurface(wells, marker=args.marker)
    print('[surface] %d bins %.0fs' % (len(surface.bx), time.time() - t0), flush=True)

    from joblib import Parallel, delayed
    res = [r for r in Parallel(n_jobs=args.jobs, backend='loky')(
        delayed(one_well)(wells[w], surface, args.exclude_radius, args.n_sub)
        for w in sorted(wells)) if r is not None]
    print('[done] %d wells %.0fs' % (len(res), time.time() - t0), flush=True)

    hm = np.array([r['heel_misfit'] for r in res])
    sr = np.array([r['surf_rmse'] for r in res])
    rho = spearmanr(hm, sr).correlation
    print('\n=== IS SURFACE QUALITY PREDICTABLE FROM THE VISIBLE HEEL? ===')
    print('   n=%d wells   Spearman rho(heel_misfit, suffix surf_rmse) = %.3f' % (len(res), rho))
    print('   heel_misfit: median %.1f ft  p90 %.1f' % (np.median(hm), np.percentile(hm, 90)))
    print('   surf_rmse  : median %.1f ft  p90 %.1f' % (np.median(sr), np.percentile(sr, 90)))
    print('\n   surf_rmse by heel_misfit decile (does the gate separate?):')
    print('   %-14s %8s %10s %10s' % ('heel decile', 'n', 'medHeel', 'medSurfRMSE'))
    q = np.argsort(hm)
    for i, f in enumerate(np.array_split(q, 10)):
        print('   %-14d %8d %10.1f %10.1f' % (i + 1, len(f), np.median(hm[f]), np.median(sr[f])))
    for thr in (5, 10, 15, 20, 30):
        m = hm < thr
        if m.sum() > 5:
            print('   heel_misfit < %2d ft : %3d wells (%4.1f%%), median surf_rmse %5.1f  (p90 %5.1f)'
                  % (thr, m.sum(), 100 * m.mean(), np.median(sr[m]), np.percentile(sr[m], 90)))
    np.savez('/home/hice1/kpatel3009/scratch/rogii/repro/heelgate.npz',
             wids=np.array([r['wid'] for r in res]), heel_misfit=hm, surf_rmse=sr)
    print('\nwrote heelgate.npz')


if __name__ == '__main__':
    main()
