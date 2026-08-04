#!/usr/bin/env python
"""WHY does the PF lose the track late while the exact grid does not?

Facts so far:
  * PF is INSENSITIVE to n_particles: 500 -> 128k moves RMSE 44.58 -> 43.68.
    => this is NOT ordinary sample impoverishment in position (that WOULD fix).
  * PF and grid agree for the first ~1000 stations (RMSE 5.57 vs 5.43), then
    diverge: at station 5224 the PF is -48 ft off truth, the grid -0.09 ft.
    => the emission / init / dynamics MATCH.  The disagreement is accumulated.

HYPOTHESIS (to be tested here, not assumed): RATE-DIMENSION DEGENERACY.
`rate` is a slowly-varying latent.  Resampling duplicates whole particles, and
the only rate diversity ever re-injected is RR=0.001 of jitter at resample time
plus VN=0.002/step.  Once the weighted spread of `rate` collapses, every particle
shares ~the same dip, the AR(1) (MOM=0.998, mean 0) drags that shared dip to
ZERO, and the filter can no longer represent "the dip is sustained at 0.04".
Crucially this failure is SCALE-INVARIANT: n_eff is a ratio, so resampling fires
just as often at N=128k => MORE PARTICLES CANNOT FIX IT.  That is exactly the
observed insensitivity to N.

PREDICTION (falsifiable): the PF's weighted sd of `rate` collapses far below the
grid's exact posterior sd of `rate`, and the PF's posterior-mean rate decays
toward 0 while the grid's stays near the true sustained dip.

This re-implements the PF loop ONLY to instrument it (rogii_repro.py is imported
elsewhere and must not be touched); the dynamics lines are copied verbatim.
"""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/scripts'))
from tvt.io import load_dataset, data_root
import rogii_gridhmm as G

WELLS = ['5f4d2a52', '81bf5923']


def pf_instrumented(hw, tw, n_particles, seed=0):
    """VERBATIM copy of R.run_particle_filter's loop + rate diagnostics."""
    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)
    kn = hw[hw['TVT_input'].notna()]; ev = hw[hw['TVT_input'].isna()]
    last = kn.iloc[-1]
    last_tvt = float(last['TVT_input']); last_Z = float(last['Z']); last_MD = float(last['MD'])
    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))
    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values); dz = np.diff(tail['Z'].values); dm = np.diff(tail['MD'].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    N = n_particles
    rng = np.random.default_rng(seed)
    ls = last_tvt + last_Z
    pos = ls + 4.5 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N
    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5
    md_v = ev['MD'].values.astype(float); z_v = ev['Z'].values.astype(float)
    gr_v = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)[ev.index]
    res = np.empty(len(ev)); rate_mean = np.empty(len(ev)); rate_sd = np.empty(len(ev))
    n_uniq = np.empty(len(ev)); neff_a = np.empty(len(ev)); n_res = 0
    prev_MD = last_MD
    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = 0.0 + MOM * (rate - 0.0) + VN * rng.standard_normal(N)
        pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = pos - z_v[i]
        tvt_p = np.clip(tvt_p, tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d**2, 600.)), 1e-300)
        w = w * lk
        ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        neff = 1.0 / (w**2).sum()
        neff_a[i] = neff / N
        if neff < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
            n_res += 1
        rm_ = float(np.dot(w, rate)); rate_mean[i] = rm_
        rate_sd[i] = float(np.sqrt(max(np.dot(w, (rate - rm_)**2), 0)))
        n_uniq[i] = len(np.unique(pos))
        res[i] = float(np.dot(w, pos - z_v[i]))
        prev_MD = md_v[i]
    return res, rate_mean, rate_sd, n_uniq, neff_a, n_res, ir, gs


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
        truth = np.asarray(wd.tvt_true, float)
        U_t = truth[ev] + Z[ev]
        T = len(ev)
        # true sustained dip, from truth -- DIAGNOSTIC ONLY, feeds nothing
        true_dip = np.gradient(U_t, MD[ev])
        print('\n=== %s  n_ev=%d ===' % (wid, T))
        for N in (500, 32000):
            res, rmn, rsd, nu, neff, nres, ir, gs = pf_instrumented(hw, tw, N)
            print('  --- PF N=%-6d  ir=%.4f  resamples=%d/%d ---' % (N, ir, nres, T))
            print('     %8s %10s %10s %10s %9s %9s' % ('station', 'E[rate]', 'sd[rate]',
                                                       'true_dip', 'uniq_pos', 'neff/N'))
            for i in [0, 100, 500, 1000, 2000, 3000, T - 1]:
                if i >= T: continue
                print('     %8d %10.5f %10.6f %10.5f %9d %9.3f'
                      % (i, rmn[i], rsd[i], np.mean(true_dip[max(0, i - 50):i + 50]), nu[i], neff[i]))
        # grid's exact posterior rate
        tw_s = tw.sort_values('TVT')
        tw_tvt = tw_s['TVT'].to_numpy(float); tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).to_numpy(float)
        gs, ir = G.heel_stats(hw, tw_tvt, tw_gr)
        gr_v = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).to_numpy(float)[ev]
        md_v = MD[ev]; z_v = Z[ev]
        L = 40
        blocks = [(i, min(i + L, T)) for i in range(0, T, L)]
        if len(blocks) > 1 and blocks[-1][1] - blocks[-1][0] < L // 4:
            blocks[-2] = (blocks[-2][0], blocks[-1][1]); blocks.pop()
        B = len(blocks)
        H = G.GridHMM()
        U_ps = float(tvt_in[ps]) + float(Z[ps])      # OBSERVED heel value, not truth
        r = G.solve_well(H, md_v, z_v, gr_v, tw_tvt, tw_gr, gs, U_ps,
                         float(MD[ps]), ir, np.full(B, ir), np.zeros(B), blocks,
                         want_rate=True)
        print('  --- GRID M0 (exact, same model) ---')
        print('     %8s %10s %10s %10s' % ('station', 'E[rate]', 'sd[rate]', 'true_dip'))
        for i in [0, 100, 500, 1000, 2000, 3000, T - 1]:
            if i >= T: continue
            b = min(i // L, B - 1)
            print('     %8d %10.5f %10.6f %10.5f'
                  % (i, r['rate_mean_f'][b], r['rate_sd_f'][b],
                     np.mean(true_dip[max(0, i - 50):i + 50])))
        print('  [q-grid edge mass, filtered: %.2e  (must be ~0 or the q range is too narrow)]'
              % r['edge_q'])


if __name__ == '__main__':
    main()
