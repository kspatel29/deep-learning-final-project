#!/usr/bin/env python
"""WHERE do the PF and the grid filter diverge?

Established: the PF is CONVERGED (500 -> 128k particles does not move its RMSE:
44.58 -> 43.68).  So PF@128k IS the exact filtered mean of the PF's model.  My
grid M0_filt claims 7.2 on the same well under what I asserted is the same model.
Both cannot be true.  This localises the disagreement.

Compares the FILTERED trajectory E[U_i | y_{1:i}] station by station:
  - PF @ N=128k (converged reference for the PF's model)
  - grid M0 filtered
  - truth
If they agree early and diverge late  -> a dynamics/frame bug.
If they disagree from station ~1      -> an emission/init bug.
Also isolates the ONE documented deviation: the PF's per-step hard clip
    tvt_p = np.clip(tvt_p, tw_tvt[0]-100, tw_tvt[-1]+100)
by reporting how often the truth/PF sit against that clip.
"""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/scripts'))
from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R
import rogii_gridhmm as G

WELLS = ['5f4d2a52', '81bf5923']


def main():
    wells = load_dataset(data_root(), 'train')
    for wid in WELLS:
        wd = wells[wid]
        hw = wd.features.copy().reset_index(drop=True)
        tw = wd.typewell.copy()
        tvt_in = hw['TVT_input'].to_numpy(float)
        ev = np.flatnonzero(~np.isfinite(tvt_in))
        kn = np.flatnonzero(np.isfinite(tvt_in))
        ps = int(kn[-1])
        Z = hw['Z'].to_numpy(float); MD = hw['MD'].to_numpy(float)
        last_tvt = float(tvt_in[ps]); U_ps = last_tvt + Z[ps]; md_ps = float(MD[ps])
        truth = np.asarray(wd.tvt_true, float)
        tw_s = tw.sort_values('TVT')
        tw_tvt = tw_s['TVT'].to_numpy(float)
        tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).to_numpy(float)
        gs, ir = G.heel_stats(hw, tw_tvt, tw_gr)
        gr_v = (hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
                .to_numpy(float)[ev])
        md_v = MD[ev]; z_v = Z[ev]; T = len(ev)

        lo, hi = tw_tvt[0] - 100, tw_tvt[-1] + 100
        tt = truth[ev]
        print('\n=== %s  n_ev=%d  ir=%.5f  gs=%.2f ===' % (wid, T, ir, gs))
        print('  typewell TVT [%.1f, %.1f]  PF hard clip -> [%.1f, %.1f]'
              % (tw_tvt[0], tw_tvt[-1], lo, hi))
        print('  TVT(PS)=%.1f   truth TVT range over suffix [%.1f, %.1f]'
              % (last_tvt, tt.min(), tt.max()))
        print('  truth rows AT/BEYOND the PF clip: %d / %d  (%.1f%%)'
              % (((tt <= lo) | (tt >= hi)).sum(), T, 100.0 * ((tt <= lo) | (tt >= hi)).mean()))

        p_pf, _ = R.run_particle_filter(hw, tw, n_particles=128000, seed=0)
        u_pf = p_pf[ev] + z_v

        L = 40
        blocks = [(i, min(i + L, T)) for i in range(0, T, L)]
        if len(blocks) > 1 and blocks[-1][1] - blocks[-1][0] < L // 4:
            blocks[-2] = (blocks[-2][0], blocks[-1][1]); blocks.pop()
        B = len(blocks)
        H = G.GridHMM(h_r=0.1, r_max=200.0, h_q=0.005, q_max=0.15, L=L)
        r = G.solve_well(H, md_v, z_v, gr_v, tw_tvt, tw_gr, gs, U_ps, md_ps, ir,
                         np.full(B, ir), np.zeros(B), blocks)
        u_g = r['filt']
        u_t = tt + z_v

        print('  %8s %10s %10s %10s | %9s %9s' % ('station', 'truth U', 'PF U', 'grid U',
                                                  'PF-truth', 'grid-truth'))
        for i in [0, 20, 40, 80, 160, 320, 640, 1280, 2560, T - 1]:
            if i >= T:
                continue
            print('  %8d %10.2f %10.2f %10.2f | %+9.2f %+9.2f'
                  % (i, u_t[i], u_pf[i], u_g[i], u_pf[i] - u_t[i], u_g[i] - u_t[i]))
        for nm, u in (('PF@128k', u_pf), ('grid M0', u_g)):
            for k in (200, 1000, T):
                e = u[:k] - u_t[:k]
                print('  %-9s first %5d stations: RMSE=%8.3f  bias=%+8.3f' % (nm, k, np.sqrt((e * e).mean()), e.mean()))


if __name__ == '__main__':
    main()
