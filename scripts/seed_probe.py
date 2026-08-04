"""Q4 follow-up: can the PF's OWN seed disagreement predict its OWN error?

WHY: on the 28 smoke wells, rho(ctrl_rmse, a0_damage) = -0.802 and
rho(surf_rmse - ctrl_rmse, a0_damage) = +0.915, while rho(surf_rmse, a0_damage)
= +0.138.  So a trust gate does NOT need to know the surface is bad -- it needs
to know whether the PF is ALREADY BAD.  The 128-seed pool is run anyway, and its
DISAGREEMENT is a free, fully LEGAL (no truth, no target-well markers) proxy for
the PF's own uncertainty.  Test: rho(seed spread, ctrl_rmse).
"""
import os, sys, numpy as np, time
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/scripts'))
from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R
from scipy.stats import spearmanr
import json

rows = json.load(open('/home/hice1/kpatel3009/scratch/rogii/repro/surfshape_smoke2.json'))
wells = load_dataset(data_root(), 'train')


def one(r):
    wd = wells[r['wid']]
    hw = wd.features.copy().reset_index(drop=True)
    tw = wd.typewell.copy()
    tvt_in = hw['TVT_input'].to_numpy(float)
    ev = np.flatnonzero(~np.isfinite(tvt_in))
    pred_arr, liks = R.run_pf_seeds(hw, tw, n_particles=500, n_seeds=128)
    P = pred_arr[:, ev]                     # (128, n_ev)
    sd = P.std(0)
    ln = liks - liks.max()
    w = np.exp(ln / 8.0); w /= w.sum()
    mu = (w[:, None] * P).sum(0)
    wsd = np.sqrt((w[:, None] * (P - mu) ** 2).sum(0))
    return dict(wid=r['wid'], ctrl=r['rmse_ctrl'],
                surf=r['surf_rmse_500'], a0=r['rmse_A0_a.05_r500'],
                seed_sd=float(sd.mean()), seed_sd_end=float(sd[-1]),
                seed_sd_wt=float(wsd.mean()), lik_sd=float(np.std(liks)),
                lik_rng=float(liks.max() - liks.min()))


from joblib import Parallel, delayed
t0 = time.time()
out = [o for o in Parallel(n_jobs=28, backend='loky')(delayed(one)(r) for r in rows) if o]
print('[%.0fs]' % (time.time() - t0))
print('%-10s %8s %8s %8s %9s %9s %9s %9s' % ('well', 'ctrl', 'surf', 'a0dmg',
                                             'seed_sd', 'sd_end', 'sd_wt', 'lik_sd'))
for p in sorted(out, key=lambda x: -x['ctrl']):
    print('%-10s %8.2f %8.1f %+8.2f %9.2f %9.2f %9.2f %9.1f'
          % (p['wid'], p['ctrl'], p['surf'], p['a0'] - p['ctrl'],
             p['seed_sd'], p['seed_sd_end'], p['seed_sd_wt'], p['lik_sd']))

c = np.array([p['ctrl'] for p in out]); s = np.array([p['surf'] for p in out])
d = np.array([p['a0'] - p['ctrl'] for p in out])
print('\n=== Spearman rho (n=%d) -- ALL of these signals are LEGAL ===' % len(out))
print('%-10s %12s %14s %16s' % ('signal', 'vs ctrl', 'vs a0_damage', 'vs surf-ctrl'))
for k in ['seed_sd', 'seed_sd_end', 'seed_sd_wt', 'lik_sd', 'lik_rng']:
    v = np.array([p[k] for p in out])
    print('%-10s %12.3f %14.3f %16.3f' % (k, spearmanr(v, c).correlation,
                                          spearmanr(v, d).correlation,
                                          spearmanr(v, s - c).correlation))
print('\n(reference, ILLEGAL oracles: rho(ctrl,damage)=%+.3f  rho(surf-ctrl,damage)=%+.3f)'
      % (spearmanr(c, d).correlation, spearmanr(s - c, d).correlation))

# gate simulation: use seed_sd to decide alpha, compare pooled to fixed choices
nev = None
