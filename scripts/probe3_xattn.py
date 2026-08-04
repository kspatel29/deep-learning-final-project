#!/usr/bin/env python
"""PROBE 3 -- the INFORMATION BUDGET.  How much can ANY emission know?

Probe 1+2 established the emission is mis-calibrated, and that the lateral's fast
GR wiggle is not stratigraphic.  Before building a learned emission, bound what
is left to win:

 Q6  the typewell `Geology` column is UNUSED by the whitelist.  Does the well
     even traverse >1 geology unit?  (if not, it carries no TVT information)
 Q7  ORACLE-EMISSION CEILING.  Give the emission PERFECT knowledge and ask what
     TVT precision the GR channel can support:  for the true TVT path, compute
     the local typewell GR SLOPE dGR/dTVT and the residual sd, both at the best
     smoothing.  sd_TVT(1 station) = resid_sd/|dGR/dTVT|; with tau_eff correlated
     stations over the suffix the achievable sd is sd_TVT*sqrt(tau_eff/N).
     This is a HARD FLOOR on any emission that is a function of GR alone.
 Q8  IDENTIFIABILITY.  Is the typewell GR profile even MONOTONIC over the band
     the well occupies?  If GR(TVT) is flat or ambiguous there, the emission is
     blind no matter how it is parameterised.
 Q9  what does the BEST-CASE emission-only (no dynamics) estimate of TVT look
     like: argmax/mean of the smoothed likelihood over the true band?
"""
import os, sys
import numpy as np
from scipy.ndimage import uniform_filter1d
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
from tvt.io import load_dataset, data_root
import pandas as pd
import glob


def tau_eff(x, max_lag=600):
    x = np.asarray(x, float); x = x - x.mean()
    v = float((x * x).mean())
    if v <= 0:
        return np.nan
    s = 1.0
    for L in range(1, min(int(max_lag), len(x))):
        r = float((x[:-L] * x[L:]).mean()) / v
        if r <= 0.0:
            break
        s += 2.0 * r
    return s


def main():
    root = data_root()
    wells = load_dataset(root, 'train')
    wells = {w: d for w, d in wells.items() if d.tvt_true is not None}

    # ---- Q6 geology: reload raw typewells (the loader drops the column)
    ngeo = []
    for wid in sorted(wells)[:200]:
        p = os.path.join(root, 'train', '%s__typewell.csv' % wid)
        try:
            tw = pd.read_csv(p)
        except Exception:
            continue
        if 'Geology' not in tw.columns:
            continue
        d = wells[wid]
        truth = np.asarray(d.tvt_true, float)
        ev = np.flatnonzero(~np.isfinite(d.features['TVT_input'].to_numpy(float)))
        if len(ev) < 50:
            continue
        lo, hi = np.nanmin(truth[ev]), np.nanmax(truth[ev])
        m = (tw['TVT'].to_numpy(float) >= lo) & (tw['TVT'].to_numpy(float) <= hi)
        g = tw['Geology'][m].dropna()
        ngeo.append((tw['Geology'].nunique(), g.nunique(), float(hi - lo)))
    if ngeo:
        a = np.array(ngeo, float)
        print('=== Q6 typewell Geology over the band the well ACTUALLY traverses ===')
        print('   units in whole typewell        med=%.1f' % np.median(a[:, 0]))
        print('   units inside the well TVT band med=%.1f  p90=%.1f  frac(==1)=%.3f'
              % (np.median(a[:, 1]), np.percentile(a[:, 1], 90), float((a[:, 1] <= 1).mean())))
        print('   band width (ft TVT)            med=%.1f' % np.median(a[:, 2]))
        print('   => if most wells span >1 unit, geology is a usable coarse matcher.')

    rows = []
    for wid in sorted(wells):
        d = wells[wid]
        hw = d.features
        tvt_in = hw['TVT_input'].to_numpy(float)
        ev = np.flatnonzero(~np.isfinite(tvt_in))
        if len(ev) < 50:
            continue
        GR = hw['GR'].interpolate(limit_direction='both').to_numpy(float)
        truth = np.asarray(d.tvt_true, float)
        tw = d.typewell.sort_values('TVT')
        tw_tvt = tw['TVT'].to_numpy(float)
        tw_gr = tw['GR'].fillna(tw['GR'].mean()).to_numpy(float)

        t_ev = truth[ev]
        y = uniform_filter1d(GR[ev], 51, mode='nearest')     # best smoothing (probe 2)
        eg = np.interp(t_ev, tw_tvt, tw_gr)
        resid = y - eg
        rsd = float(np.std(resid))
        te = tau_eff(resid)

        # ---- Q7 local typewell slope over the traversed band
        lo, hi = float(np.min(t_ev)), float(np.max(t_ev))
        m = (tw_tvt >= lo - 5) & (tw_tvt <= hi + 5)
        if m.sum() < 5:
            continue
        gsl = np.gradient(tw_gr[m], tw_tvt[m])
        slope_absmed = float(np.median(np.abs(gsl)))
        # robust "useful" slope: the sd of GR across the band per ft of band
        band_gr_sd = float(np.std(tw_gr[m]))
        eff_slope = band_gr_sd / max(hi - lo, 1e-6)

        N = len(ev)
        n_eff = N / max(te, 1.0)
        sd_1 = rsd / max(slope_absmed, 1e-6)
        sd_pool = sd_1 / np.sqrt(max(n_eff, 1.0))

        # ---- Q8 identifiability: monotone GR over the band?
        # fraction of the band where |dGR/dTVT| exceeds the noise-equivalent slope
        need = rsd / 10.0     # slope needed to resolve 10 ft
        frac_res = float(np.mean(np.abs(gsl) > need))

        rows.append(dict(wid=wid, rsd=rsd, te=te, N=N, n_eff=n_eff,
                         slope=slope_absmed, eff_slope=eff_slope, band=hi - lo,
                         sd_1=sd_1, sd_pool=sd_pool, frac_res=frac_res,
                         band_gr_sd=band_gr_sd))

    def col(k):
        return np.array([r[k] for r in rows], float)
    print('\n=== Q7 ORACLE EMISSION CEILING (GR channel, best 51ft smoothing) ===')
    print('   n=%d wells' % len(rows))
    for k, lab in (('rsd', 'resid sd @51ft smooth'), ('te', 'tau_eff of that resid'),
                   ('n_eff', 'N_eff = N/tau_eff'), ('band', 'TVT band traversed (ft)'),
                   ('band_gr_sd', 'typewell GR sd over band'),
                   ('slope', '|dGR/dTVT| median over band'),
                   ('sd_1', 'TVT sd from ONE station (ft)'),
                   ('sd_pool', 'TVT sd pooled over N_eff (ft)')):
        v = col(k)
        print('   %-30s med=%9.3f  p10=%9.3f  p90=%9.3f'
              % (lab, np.nanmedian(v), np.nanpercentile(v, 10), np.nanpercentile(v, 90)))
    print('\n   *** sd_pool is the FLOOR for a GR-only emission with PERFECT calibration')
    print('       and perfect dynamics.  Compare to ctrl GOOD RMSE 6.0950 and the')
    print('       bulk target 5.11.')
    v = col('sd_pool')
    print('   frac of wells with sd_pool < 5.11 ft: %.3f' % float(np.mean(v < 5.11)))
    print('   frac of wells with sd_pool < 2.00 ft: %.3f' % float(np.mean(v < 2.0)))

    print('\n=== Q8 IDENTIFIABILITY: is the typewell GR informative over the band? ===')
    v = col('frac_res')
    print('   frac of the band where |dGR/dTVT| resolves 10 ft:  med=%.3f p10=%.3f p90=%.3f'
          % (np.nanmedian(v), np.nanpercentile(v, 10), np.nanpercentile(v, 90)))
    print('   frac of wells where that is < 0.10 (emission ~BLIND): %.3f'
          % float(np.mean(v < 0.10)))


if __name__ == '__main__':
    main()
