#!/usr/bin/env python
"""IS THE GRID CONVERGED?  (the decisive test)

State of the evidence:
  * PF and grid AGREE for the first ~1000 stations => same emission, same init,
    same dynamics.  The implementations match where the PF is reliable.
  * The PF's rate estimate is demonstrably NOT converged in N: at station 3000 of
    5f4d2a52 it reads 0.0047 (N=500) vs 0.0090 (N=32k); at the last station
    0.0906 vs 0.0561.  RMSE hides this because it SATURATES: once the drift is
    lost by station ~2000 you score ~43 whatever you do.  My earlier claim that
    "the PF is converged because RMSE is flat in N" was WRONG -- flat RMSE is a
    saturated statistic, not evidence of convergence.
  * Textbook expectation: a BOOTSTRAP PF proposes from the prior, so tracking a
    sustained dip of 0.03-0.04 for 5000 steps against an AR(1) prior that pulls
    the dip to ZERO requires N exponential in the prior->posterior distance.
    128k is nothing.  Exact DP on a grid has no such requirement.

So the grid is only trustworthy if IT is converged.  This sweeps the three
discretisation knobs and reports the filtered/smoothed answer for each.  The
constraint h_q = 2*h_R/L must hold for the exact-integer-roll trick, so the knobs
move together.

  IF the answers agree across refinements -> the grid has converged; combined
     with the PF's demonstrated non-convergence, the grid is the correct answer
     and the PF is a bad approximation of ITS OWN model.
  IF they move a lot -> my discretisation is the artefact and the 7.2 is fake.
"""
from __future__ import annotations
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/scripts'))
from tvt.io import load_dataset, data_root
import rogii_gridhmm as G

WELLS = ['5f4d2a52', '81bf5923', '4caa7289']
# (h_r, L) -> h_q = 2*h_r/L.  Spans 8x in R resolution and 4x in block length.
CFGS = [(0.1, 40), (0.05, 40), (0.05, 20), (0.2, 40), (0.1, 20), (0.025, 20), (0.1, 80)]


def rmse(a, b):
    e = np.asarray(a, float) - np.asarray(b, float)
    return float(np.sqrt(np.mean(e * e)))


def main():
    wells = load_dataset(data_root(), 'train')
    for wid in WELLS:
        wd = wells[wid]
        hw = wd.features.copy().reset_index(drop=True)
        tw = wd.typewell.copy()
        tvt_in = hw['TVT_input'].to_numpy(float)
        ev = np.flatnonzero(~np.isfinite(tvt_in)); kn = np.flatnonzero(np.isfinite(tvt_in))
        ps = int(kn[-1])
        Z = hw['Z'].to_numpy(float); MD = hw['MD'].to_numpy(float)
        truth = np.asarray(wd.tvt_true, float)[ev]
        tw_s = tw.sort_values('TVT')
        tw_tvt = tw_s['TVT'].to_numpy(float)
        tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).to_numpy(float)
        gs, ir = G.heel_stats(hw, tw_tvt, tw_gr)
        gr_v = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).to_numpy(float)[ev]
        md_v = MD[ev]; z_v = Z[ev]; T = len(ev)
        U_ps = float(tvt_in[ps]) + float(Z[ps])
        print('\n=== %s  n_ev=%d  ir=%.4f ===' % (wid, T, ir), flush=True)
        print('  %6s %5s %8s %7s %5s | %9s %9s | %9s %9s %8s'
              % ('h_r', 'L', 'h_q', 'nR', 'nq', 'filt', 'smooth', 'edgeR', 'edgeq', 'secs'))
        ref_f = ref_s = None
        for h_r, L in CFGS:
            h_q = 2.0 * h_r / L
            blocks = [(i, min(i + L, T)) for i in range(0, T, L)]
            if len(blocks) > 1 and blocks[-1][1] - blocks[-1][0] < L // 4:
                blocks[-2] = (blocks[-2][0], blocks[-1][1]); blocks.pop()
            B = len(blocks)
            H = G.GridHMM(h_r=h_r, r_max=200.0, h_q=h_q, q_max=0.15, L=L)
            t = time.time()
            r = G.solve_well(H, md_v, z_v, gr_v, tw_tvt, tw_gr, gs, U_ps, float(MD[ps]),
                             ir, np.full(B, ir), np.zeros(B), blocks, want_rate=True)
            f = rmse(r['filt'] - z_v, truth); s = rmse(r['smooth'] - z_v, truth)
            if ref_f is None:
                ref_f, ref_s = f, s
            print('  %6.3f %5d %8.4f %7d %5d | %9.4f %9.4f | %9.1e %9.1e %8.1f'
                  % (h_r, L, h_q, H.n_r, H.n_q, f, s, r['edge'], r['edge_q'], time.time() - t),
                  flush=True)
        print('  spread across refinements: filt %.4f -> see column; if the column is'
              ' flat the grid has CONVERGED' % ref_f)


if __name__ == '__main__':
    main()
