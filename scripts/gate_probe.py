"""Q4 probe: is there a LEGAL per-well signal that predicts a GARBAGE surface?

heel misfit FAILED (rho=0.181).  Candidates here use ONLY neighbour train labels
+ the target well's own known X/Y trajectory -- never its TVT/markers:
  plane_res : RMS residual of the local plane fit over the k neighbour bins
              (= how much the neighbours DISAGREE about the marker locally).
  nbr_std   : std of the neighbour bin marker values used at each query.
  nbr_d     : mean distance to the k neighbour bins (well density / geometry).
  su_curv   : roughness of the surface's own along-path 2nd difference (no truth).
Scored against surf_rmse_500 (truth) and against the A0 damage (truth) -- truth
is used ONLY to SCORE the candidate gate, never inside it.
"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/scripts'))
from tvt.io import load_dataset, data_root
from rogii_dipprior import MarkerSurface
from scipy.stats import spearmanr

R_EXCL = 500.0
rows = json.load(open('/home/hice1/kpatel3009/scratch/rogii/repro/surfshape_smoke2.json'))
wids = [r['wid'] for r in rows]
wells = load_dataset(data_root(), 'train')
wells = {w: d for w, d in wells.items() if d.tvt_true is not None and d.tops is not None}
surf = MarkerSurface(wells, marker='ASTNU')


def probe(wd):
    hw = wd.features.copy().reset_index(drop=True)
    tvt_in = hw['TVT_input'].to_numpy(float)
    ev = np.flatnonzero(~np.isfinite(tvt_in)); kn = np.flatnonzero(np.isfinite(tvt_in))
    X = hw['X'].to_numpy(float); Y = hw['Y'].to_numpy(float)
    wc = surf.wcode[wd.well_id]
    q = ev[::25]                       # subsample the path: cheap
    Q = np.column_stack([X[q], Y[q]])
    kp = min(surf.k_pool, len(surf.bx))
    dist, idx = surf.tree.query(Q, k=kp, workers=1)
    pr, ns, nd = [], [], []
    for i in range(len(Q)):
        c = idx[i]; d = dist[i]
        keep = (surf.bw[c] != wc) & (d > R_EXCL)
        c = c[keep]; d = d[keep]
        if len(c) < 6:
            continue
        c = c[:surf.k]; d = d[:surf.k]
        px, py, pm = surf.bx[c], surf.by[c], surf.bm[c]
        A = np.column_stack([px - Q[i, 0], py - Q[i, 1], np.ones(len(c))])
        coef, *_ = np.linalg.lstsq(A, pm, rcond=None)
        pr.append(float(np.sqrt(np.mean((pm - A @ coef) ** 2))))
        ns.append(float(np.std(pm))); nd.append(float(np.mean(d)))
    if not pr:
        return None
    return dict(plane_res=float(np.median(pr)), plane_res_p90=float(np.percentile(pr, 90)),
                nbr_std=float(np.median(ns)), nbr_d=float(np.median(nd)))


out = []
for r in rows:
    p = probe(wells[r['wid']])
    if p is None:
        continue
    p.update(wid=r['wid'], surf_rmse=r.get('surf_rmse_500', np.nan),
             ctrl=r['rmse_ctrl'], a0=r.get('rmse_A0_a.05_r500', np.nan))
    p['a0_damage'] = p['a0'] - p['ctrl']          # >0 = A0 HURT this well
    out.append(p)

print('%-10s %9s %9s %9s %9s %8s %8s %8s' % ('well', 'plane_res', 'pr_p90', 'nbr_std',
                                             'nbr_d', 'surf', 'ctrl', 'a0dmg'))
for p in sorted(out, key=lambda x: -x['surf_rmse']):
    print('%-10s %9.2f %9.2f %9.2f %9.0f %8.1f %8.2f %+8.2f'
          % (p['wid'], p['plane_res'], p['plane_res_p90'], p['nbr_std'], p['nbr_d'],
             p['surf_rmse'], p['ctrl'], p['a0_damage']))

sr = np.array([p['surf_rmse'] for p in out])
dmg = np.array([p['a0_damage'] for p in out])
print('\n=== Spearman rho (n=%d) ===' % len(out))
print('%-12s %12s %12s' % ('signal', 'vs surf_rmse', 'vs a0_damage'))
for k in ['plane_res', 'plane_res_p90', 'nbr_std', 'nbr_d']:
    v = np.array([p[k] for p in out])
    print('%-12s %12.3f %12.3f' % (k, spearmanr(v, sr).correlation, spearmanr(v, dmg).correlation))
print('%-12s %12s %12.3f' % ('surf_rmse', '-', spearmanr(sr, dmg).correlation))
