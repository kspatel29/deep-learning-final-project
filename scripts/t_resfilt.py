#!/usr/bin/env python
"""Fast unit gates for rogii_resfilt, on ONE well, few seeds. No sbatch needed."""
import os, sys, numpy as np
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/scripts'))
from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R
import rogii_resfilt as F

wells = load_dataset(data_root(), 'train')
wid = '5f4d2a52'
wd = wells[wid]
hw = wd.features.copy().reset_index(drop=True)
tw = wd.typewell.copy()
tvt_in = hw['TVT_input'].to_numpy(float)
ev_idx = np.flatnonzero(~np.isfinite(tvt_in))
kn_idx = np.flatnonzero(np.isfinite(tvt_in))
ps = int(kn_idx[-1])
MD = hw['MD'].to_numpy(float); Z = hw['Z'].to_numpy(float)
ls = float(tvt_in[ps]) + float(Z[ps])
md_ext = np.concatenate([[MD[ps]], MD[ev_idx]])

print('well=%s n_ev=%d' % (wid, len(ev_idx)))

# ---- GATE A: mode='u', surf_g=None  ==  the ORIGINAL rogii_repro PF --------
a, la = F.run_particle_filter(hw, tw, n_particles=500, seed=3)
b, lb = R.run_particle_filter(hw, tw, n_particles=500, seed=3)
print('GATE A  copy vs rogii_repro      max|d|=%.3e  dlik=%.3e  %s'
      % (np.nanmax(np.abs(a - b)), abs(la - lb),
         'OK' if np.nanmax(np.abs(a - b)) == 0 else '*** FAIL ***'))

# ---- GATE B: mode='res' with g==0  ==  the ORIGINAL (algebraically) --------
c, lc = F.run_particle_filter(hw, tw, n_particles=500, seed=3, mode='res')
print('GATE B  res(g=0) vs original     max|d|=%.3e  %s'
      % (np.nanmax(np.abs(c - b)), 'OK(exact)' if np.nanmax(np.abs(c - b)) == 0 else 'fp-drift'))

# ---- GATE C: beta=0 gradient  ==  the ORIGINAL ----------------------------
g0 = np.zeros(len(ev_idx))
d_, _ = F.run_particle_filter(hw, tw, n_particles=500, seed=3, surf_g=g0, g_ps=0.0)
print('GATE C  u(beta=0) vs original    max|d|=%.3e  %s'
      % (np.nanmax(np.abs(d_ - b)), 'OK' if np.nanmax(np.abs(d_ - b)) == 0 else '*** FAIL ***'))

# ---- GATE D: G1 vs G2 with a REAL gradient (algebraic identity) ------------
from rogii_dipprior import MarkerSurface
w2 = {w: d for w, d in wells.items() if d.tvt_true is not None and d.tops is not None}
surface = MarkerSurface(w2, marker='ASTNU')
X = hw['X'].to_numpy(float); Y = hw['Y'].to_numpy(float)
su = F._surf_u(wd, surface, X, Y, Z, ev_idx, ps, float(tvt_in[ps]), 500.0)
assert su is not None
su_ext = np.concatenate([[ls], su])
print('su_ps==ls exactly? %s   (|su_ext[0]-ls|=%.3e)' % (su_ext[0] == ls, abs(su_ext[0] - ls)))
for h in (0.0, 200.0):
    g = F.make_g(md_ext, su_ext, h)
    p1, _ = F.run_particle_filter(hw, tw, n_particles=500, seed=3, mode='res', surf_g=g, g_ps=float(g[0]))
    p2, _ = F.run_particle_filter(hw, tw, n_particles=500, seed=3, mode='u', surf_g=g, g_ps=float(g[0]))
    e = np.nanmax(np.abs(p1 - p2))
    print('GATE D  h=%-6g G1 vs G2       max|d|=%.3e  rmse1=%.3f rmse2=%.3f'
          % (h, e, F._rmse(p1[ev_idx], wd.tvt_true[ev_idx]), F._rmse(p2[ev_idx], wd.tvt_true[ev_idx])))

# ---- GATE E: h=0 => su_int telescopes back to su EXACTLY -------------------
g = F.make_g(md_ext, su_ext, 0.0)
dm_all = np.maximum(np.diff(md_ext), 1.0)
su_int = ls + np.cumsum(g * dm_all)
print('GATE E  su_int(h=0) vs su        max|d|=%.3e  %s'
      % (np.max(np.abs(su_int - su)), 'OK' if np.max(np.abs(su_int - su)) < 1e-6 else '*** FAIL ***'))

# ---- GATE F: shift-invariance of the GRADIENT coupling --------------------
# su -> su+37 must leave G1 UNCHANGED (no level info enters).
su2 = su + 37.0
g_a = F.make_g(md_ext, np.concatenate([[ls], su]), 200.0)
g_b = F.make_g(md_ext, np.concatenate([[ls], su2]), 200.0)
print('GATE F  grad shift-invariance    max|dg|=%.3e  %s'
      % (np.max(np.abs(g_a - g_b)), 'note: su_ext[0]=ls is NOT shifted -> see below'))

# ---- diagnostic: per-station gradient error vs scale -----------------------
truth = np.asarray(wd.tvt_true, float)[ev_idx]
u_true_ext = np.concatenate([[ls], truth + Z[ev_idx]])
print('\nper-station gradient err std (this well, r=500):')
for h in (0.0, 200.0, 1000.0, 5000.0):
    ge = F.make_g(md_ext, su_ext, h) - F.make_g(md_ext, u_true_ext, h)
    print('   h=%-7g std=%.4f  bias=%+.4f' % (h, np.std(ge), np.mean(ge)))
dip_true = (u_true_ext[-1] - ls) / (md_ext[-1] - md_ext[0])
dip_surf = (su[-1] - ls) / (md_ext[-1] - md_ext[0])
print('   sustained dip: true=%+.4f surf=%+.4f err=%+.4f' % (dip_true, dip_surf, dip_surf - dip_true))
