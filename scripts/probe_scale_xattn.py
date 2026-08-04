#!/usr/bin/env python
"""SCALE PROBE -- decides the cost-volume architecture BEFORE building it.

Questions (all measured, none assumed):
 Q1  typewell: TVT span, sampling interval, n points.
 Q2  lateral suffix: TVT excursion, |dTVT/dMD| distribution.
 Q3  THE ONE THAT MATTERS: over a lateral window of W ft MD, how much TVT is
     traversed?  If a +-64 ft MD window spans << the typewell sampling
     interval, then short-scale lateral GR wiggle CANNOT be stratigraphic
     and a small-window shape matcher is matching NOISE.
 Q4  how well does typewell GR at the TRUE TVT explain lateral GR?  (oracle
     residual vs the incumbent's `gs`).  This upper-bounds any emission that
     is a function of GR_typewell(TVT) alone.
 Q5  at what MD lag does lateral GR decorrelate, vs the MD lag needed to
     traverse one typewell GR correlation length in TVT?
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
from tvt.io import load_dataset, data_root

TAIL = ['5f4d2a52', '81bf5923', '4caa7289', 'ab112491', 'bb682ebd',
        '11d0f5ac', '8612b37f', 'd924e971', '05a0ee4d']


def acorr_len(x, max_lag, thresh=0.5):
    """lag at which normalized autocorrelation of x first drops below thresh."""
    x = np.asarray(x, float)
    x = x - x.mean()
    v = float((x * x).mean())
    if v <= 0:
        return np.nan
    for L in range(1, int(max_lag)):
        if L >= len(x):
            return np.nan
        c = float((x[:-L] * x[L:]).mean()) / v
        if c < thresh:
            return L
    return np.nan


def main():
    wells = load_dataset(data_root(), 'train')
    wells = {w: d for w, d in wells.items() if d.tvt_true is not None}
    wids = sorted(wells)
    print('[load] %d train wells' % len(wids), flush=True)

    rows = []
    for wid in wids:
        d = wells[wid]
        hw = d.features
        tvt_in = hw['TVT_input'].to_numpy(float)
        ev = np.flatnonzero(~np.isfinite(tvt_in))
        kn = np.flatnonzero(np.isfinite(tvt_in))
        if len(ev) < 50 or len(kn) < 10:
            continue
        MD = hw['MD'].to_numpy(float)
        GR = hw['GR'].interpolate(limit_direction='both').to_numpy(float)
        truth = np.asarray(d.tvt_true, float)
        tw = d.typewell.sort_values('TVT')
        tw_tvt = tw['TVT'].to_numpy(float)
        tw_gr = tw['GR'].fillna(tw['GR'].mean()).to_numpy(float)

        t_ev = truth[ev]
        md_ev = MD[ev]
        dtvt = np.gradient(t_ev, md_ev)

        # Q4 oracle residual: typewell GR at TRUE TVT vs lateral GR
        eg = np.interp(t_ev, tw_tvt, tw_gr)
        resid = GR[ev] - eg
        # the incumbent's gs, computed on the heel exactly as rogii_repro does
        tw_at_k = np.interp(tvt_in[kn], tw_tvt, tw_gr)
        gs = float(np.clip(np.nanstd(np.nan_to_num(hw['GR'].to_numpy(float)[kn]) - tw_at_k), 10., 60.))
        # how much of lateral GR variance does the oracle typewell explain?
        r2 = 1.0 - float(np.var(resid)) / max(float(np.var(GR[ev])), 1e-9)

        rows.append(dict(
            wid=wid, n_ev=len(ev),
            tw_span=float(tw_tvt[-1] - tw_tvt[0]),
            tw_n=len(tw_tvt),
            tw_dt=float(np.median(np.diff(tw_tvt))),
            tw_acorr_ft=acorr_len(tw_gr, 400) * float(np.median(np.diff(tw_tvt))),
            md_span=float(md_ev[-1] - md_ev[0]),
            tvt_excursion=float(t_ev.max() - t_ev.min()),
            dtvt_absmed=float(np.median(np.abs(dtvt))),
            dtvt_abs_p90=float(np.percentile(np.abs(dtvt), 90)),
            gr_acorr_ft=acorr_len(GR[ev], 600),
            oracle_resid_sd=float(np.std(resid)),
            gs=gs,
            oracle_r2=r2,
            gr_sd=float(np.std(GR[ev])),
            tw_gr_sd=float(np.std(tw_gr)),
        ))

    import numpy.lib.recfunctions  # noqa
    def col(k):
        return np.array([r[k] for r in rows], float)

    print('\n=== Q1 TYPEWELL (n=%d wells) ===' % len(rows))
    for k in ('tw_span', 'tw_n', 'tw_dt', 'tw_acorr_ft', 'tw_gr_sd'):
        v = col(k)
        print('   %-14s med=%9.3f  p10=%9.3f  p90=%9.3f' % (k, np.nanmedian(v),
              np.nanpercentile(v, 10), np.nanpercentile(v, 90)))

    print('\n=== Q2 LATERAL SUFFIX ===')
    for k in ('n_ev', 'md_span', 'tvt_excursion', 'dtvt_absmed', 'dtvt_abs_p90'):
        v = col(k)
        print('   %-14s med=%9.3f  p10=%9.3f  p90=%9.3f' % (k, np.nanmedian(v),
              np.nanpercentile(v, 10), np.nanpercentile(v, 90)))

    print('\n=== Q3 *** THE DECIDER ***: TVT traversed by an MD window ===')
    dm = col('dtvt_absmed'); d9 = col('dtvt_abs_p90'); dt = np.nanmedian(col('tw_dt'))
    print('   typewell sampling interval (median)          = %.4f ft TVT' % dt)
    print('   typewell GR corr length (acorr<0.5, median)  = %.3f ft TVT' % np.nanmedian(col('tw_acorr_ft')))
    print('   %-10s %14s %14s %12s' % ('MD window', 'TVT@med rate', 'TVT@p90 rate', '#tw samples@med'))
    for W in (8, 16, 32, 64, 128, 256, 512, 1024, 2048):
        tmed = np.nanmedian(dm) * W
        tp90 = np.nanmedian(d9) * W
        print('   +-%-8d %14.3f %14.3f %12.2f' % (W, tmed, tp90, tmed / dt))

    print('\n=== Q4 ORACLE EMISSION CEILING (typewell GR at TRUE TVT) ===')
    print('   lateral GR sd (suffix)      med=%.2f' % np.nanmedian(col('gr_sd')))
    print('   oracle residual sd          med=%.2f  p10=%.2f p90=%.2f'
          % (np.nanmedian(col('oracle_resid_sd')), np.nanpercentile(col('oracle_resid_sd'), 10),
             np.nanpercentile(col('oracle_resid_sd'), 90)))
    print('   incumbent gs (heel-fitted)  med=%.2f' % np.nanmedian(col('gs')))
    print('   oracle R^2 of lateral GR explained by typewell(TRUE TVT):')
    v = col('oracle_r2')
    print('       med=%.4f  p10=%.4f  p90=%.4f  frac<=0: %.3f'
          % (np.nanmedian(v), np.nanpercentile(v, 10), np.nanpercentile(v, 90), float((v <= 0).mean())))

    print('\n=== Q5 lateral GR autocorrelation length (MD ft, acorr<0.5) ===')
    v = col('gr_acorr_ft')
    print('   med=%.1f ft  p10=%.1f  p90=%.1f' % (np.nanmedian(v),
          np.nanpercentile(v, 10), np.nanpercentile(v, 90)))
    print('   => MD lag needed to traverse ONE typewell corr length at median rate: %.0f ft'
          % (np.nanmedian(col('tw_acorr_ft')) / np.nanmedian(dm)))


if __name__ == '__main__':
    main()
