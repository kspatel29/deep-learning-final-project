"""Fast unit checks for the surfshape PF copy (1 well, few seeds)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/scripts'))
from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R
import rogii_surfshape as S

wells = load_dataset(data_root(), 'train')
wid = '5f4d2a52'
wd = wells[wid]
hw = wd.features.copy().reset_index(drop=True)
tw = wd.typewell.copy()
tvt_in = hw['TVT_input'].to_numpy(float)
ev = np.flatnonzero(~np.isfinite(tvt_in)); kn = np.flatnonzero(np.isfinite(tvt_in))
ps = int(kn[-1]); MD = hw['MD'].to_numpy(float); Z = hw['Z'].to_numpy(float)
md_v = MD[ev]; last_MD = float(MD[ps]); ls = float(tvt_in[ps]) + float(Z[ps])
print('n_ev=%d  md_span=%.0f  mean_dMD=%.2f ft' % (len(ev), md_v[-1]-last_MD, np.diff(md_v).mean()))

# ---- 1. bit-exactness of the copy at defaults ----------------------------
for s in [0, 1, 7]:
    a, la = R.run_particle_filter(hw, tw, seed=s)
    b, lb = S.run_particle_filter(hw, tw, seed=s)
    d = np.nanmax(np.abs(a-b))
    print('seed %d  max|dpred|=%.3e  dloglik=%.3e  %s' % (s, d, abs(la-lb), 'OK' if d == 0 else 'FAIL'))

# ---- 2. A0 parity: copy with form='abs' == original with surf_u ----------
su = ls + 0.02*(md_v-last_MD) + 3.0*np.sin((md_v-last_MD)/500.)
a, _ = R.run_particle_filter(hw, tw, seed=0, surf_u=su, surf_alpha=0.05, surf_sigma=20.)
b, _ = S.run_particle_filter(hw, tw, seed=0, surf_u=su, surf_alpha=0.05, surf_sigma=20., surf_form='abs')
print('A0 parity max|d|=%.3e  %s' % (np.nanmax(np.abs(a-b)), 'OK' if np.nanmax(np.abs(a-b)) == 0 else 'FAIL'))

# ---- 3. shape forms RUN, and are INVARIANT to su -> su + k ---------------
lag = S.make_lag_j(md_v, 200.); lam = S.make_lam(md_v, last_MD, 200.)
g = S.make_g(md_v, su, 200.)
print('lag_j: %d/%d active, max lag steps=%d' % ((lag>=0).sum(), len(lag), (np.arange(len(lag))-lag)[lag>=0].max()))
for form, kw in [('diff', dict(surf_lag_j=lag, surf_sigma=0.0064*200)),
                 ('hp',   dict(surf_lam=lam, surf_sigma=0.0064*200)),
                 ('rate', dict(surf_g=g, surf_sigma=0.0064))]:
    import time; t = time.time()
    p1, _ = S.run_particle_filter(hw, tw, seed=0, surf_u=su, surf_alpha=1.0, surf_form=form, **kw)
    kw2 = dict(kw)
    if form == 'rate':
        kw2['surf_g'] = S.make_g(md_v, su + 37.0, 200.)   # gradient of a shifted su
    p2, _ = S.run_particle_filter(hw, tw, seed=0, surf_u=su + 37.0, surf_alpha=1.0, surf_form=form, **kw2)
    d = np.nanmax(np.abs(p1-p2))
    dctrl = np.nanmax(np.abs(p1 - R.run_particle_filter(hw, tw, seed=0)[0]))
    print('%-5s  shift-invariance max|d|=%.3e %s | moved-vs-ctrl=%.3f | %.1fs'
          % (form, d, 'OK' if d < 1e-9 else 'FAIL', dctrl, time.time()-t))
