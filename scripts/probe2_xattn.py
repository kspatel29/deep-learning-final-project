#!/usr/bin/env python
"""PROBE 2 -- what is ACTUALLY wrong with the incumbent emission?

Probe 1 established: lateral GR corr length 37 ft MD; one typewell corr length
costs 3500 ft MD; oracle R^2 = 0.40.  So the per-station GR likelihood is
mostly NOISE, and it is multiplied ~4840 times as if INDEPENDENT.

Hypotheses to test here:
 H1  `gs` (the incumbent's noise sd) is inflated by a fillna(0) bug on the heel.
     -> compare gs_fillna0 (incumbent) vs gs_interp vs the ORACLE suffix resid sd.
 H2  the emission OVERCOUNTS: the oracle residual is autocorrelated over ~tens of
     ft of MD, so the log-lik should be tempered by ~that factor.
     -> measure the oracle residual's own corr length + effective tempering tau.
 H3  the lateral<->typewell map is not the IDENTITY: a per-well affine (gain,
     offset) calibration -- fittable on the HEEL, no leakage -- explains more.
     -> R^2 of identity vs heel-fitted affine vs oracle-fitted affine.
 H4  the lateral GR should be SMOOTHED before matching (the fast wiggle is noise).
     -> oracle R^2 vs smoothing scale.
 H5  reliability is HETEROSCEDASTIC across wells (16.7% have R^2<=0): is the
     heel residual predictive of the suffix residual?  (=> a learnable gate)
"""
import os, sys
import numpy as np
from scipy.ndimage import uniform_filter1d
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
from tvt.io import load_dataset, data_root


def corr_len(x, max_lag=400, thresh=0.5):
    x = np.asarray(x, float); x = x - x.mean()
    v = float((x * x).mean())
    if v <= 0:
        return np.nan
    for L in range(1, min(int(max_lag), len(x))):
        if float((x[:-L] * x[L:]).mean()) / v < thresh:
            return float(L)
    return np.nan


def tau_eff(x, max_lag=600):
    """Effective independence factor: 1 + 2*sum_k rho_k (integrated autocorr).
    The log-lik of N correlated samples carries ~N/tau_eff samples' worth of
    information, so the emission should be tempered by 1/tau_eff."""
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
    wells = load_dataset(data_root(), 'train')
    wells = {w: d for w, d in wells.items() if d.tvt_true is not None}
    rows = []
    SM = (1, 5, 11, 21, 51, 101, 201, 401, 801)
    for wid in sorted(wells):
        d = wells[wid]
        hw = d.features
        tvt_in = hw['TVT_input'].to_numpy(float)
        ev = np.flatnonzero(~np.isfinite(tvt_in)); kn = np.flatnonzero(np.isfinite(tvt_in))
        if len(ev) < 50 or len(kn) < 10:
            continue
        GRraw = hw['GR'].to_numpy(float)
        GR = hw['GR'].interpolate(limit_direction='both').to_numpy(float)
        truth = np.asarray(d.tvt_true, float)
        tw = d.typewell.sort_values('TVT')
        tw_tvt = tw['TVT'].to_numpy(float); tw_gr = tw['GR'].fillna(tw['GR'].mean()).to_numpy(float)

        # ---- H1 gs variants
        tw_at_k = np.interp(tvt_in[kn], tw_tvt, tw_gr)
        gs0 = float(np.clip(np.nanstd(np.nan_to_num(GRraw[kn]) - tw_at_k), 10., 60.))   # incumbent
        gsi = float(np.clip(np.nanstd(GR[kn] - tw_at_k), 10., 60.))                      # interp fix
        gs_raw_i = float(np.nanstd(GR[kn] - tw_at_k))                                    # unclipped
        nanfrac = float(np.mean(~np.isfinite(GRraw[kn])))

        eg = np.interp(truth[ev], tw_tvt, tw_gr)
        resid = GR[ev] - eg
        orc = float(np.std(resid))

        # ---- H2 tempering
        cl = corr_len(resid); te = tau_eff(resid)

        # ---- H3 affine calibration
        def r2(pred, y):
            return 1.0 - float(np.var(y - pred)) / max(float(np.var(y)), 1e-9)
        y = GR[ev]
        r2_id = r2(eg, y)
        # heel-fitted affine: legal (uses only TVT_input + typewell)
        A = np.column_stack([tw_at_k, np.ones(len(kn))])
        try:
            cf = np.linalg.lstsq(A, GR[kn], rcond=None)[0]
        except Exception:
            cf = np.array([1.0, 0.0])
        r2_heelaff = r2(cf[0] * eg + cf[1], y)
        # oracle-fitted affine (CEILING, illegal): how much is left on the table
        A2 = np.column_stack([eg, np.ones(len(ev))])
        cf2 = np.linalg.lstsq(A2, y, rcond=None)[0]
        r2_orcaff = r2(cf2[0] * eg + cf2[1], y)

        # ---- H4 smoothing sweep (smooth the LATERAL GR, match to typewell@true)
        sm_r2 = []
        for w in SM:
            ys = uniform_filter1d(y, w, mode='nearest') if w > 1 else y
            sm_r2.append(1.0 - float(np.var(ys - eg)) / max(float(np.var(y)), 1e-9))

        # ---- H5 heel residual as a predictor of suffix residual
        heel_res = float(np.std(GR[kn] - tw_at_k))

        rows.append(dict(wid=wid, gs0=gs0, gsi=gsi, gs_raw_i=gs_raw_i, nanfrac=nanfrac,
                         orc=orc, cl=cl, te=te, r2_id=r2_id, r2_heelaff=r2_heelaff,
                         r2_orcaff=r2_orcaff, heel_res=heel_res, gain=cf2[0],
                         sm_r2=sm_r2, n_ev=len(ev)))

    def col(k):
        return np.array([r[k] for r in rows], float)
    n = len(rows)
    print('[n wells] %d' % n)

    print('\n=== H1: is `gs` inflated by the fillna(0) bug? ===')
    print('   heel GR NaN fraction        med=%.4f  p90=%.4f  frac(any NaN)=%.3f'
          % (np.median(col('nanfrac')), np.percentile(col('nanfrac'), 90),
             float((col('nanfrac') > 0).mean())))
    for k, lab in (('gs0', 'gs INCUMBENT (fillna 0)'), ('gsi', 'gs interp-fixed'),
                   ('gs_raw_i', 'gs interp, unclipped'), ('orc', 'ORACLE suffix resid sd')):
        v = col(k)
        print('   %-26s med=%7.3f  p10=%7.3f  p90=%7.3f' % (lab, np.nanmedian(v),
              np.nanpercentile(v, 10), np.nanpercentile(v, 90)))
    print('   ratio gs0/oracle            med=%.3f' % np.nanmedian(col('gs0') / col('orc')))
    print('   ratio gsi/oracle            med=%.3f' % np.nanmedian(col('gsi') / col('orc')))
    print('   frac of wells at the clip gs0==60: %.3f   gs0==10: %.3f'
          % (float((col('gs0') >= 59.999).mean()), float((col('gs0') <= 10.001).mean())))

    print('\n=== H2: OVERCOUNTING -- oracle residual autocorrelation ===')
    print('   resid corr length (rho<0.5) med=%7.2f ft   p10=%6.2f p90=%7.2f'
          % (np.nanmedian(col('cl')), np.nanpercentile(col('cl'), 10), np.nanpercentile(col('cl'), 90)))
    print('   tau_eff = 1+2*sum(rho)      med=%7.2f     p10=%6.2f p90=%7.2f'
          % (np.nanmedian(col('te')), np.nanpercentile(col('te'), 10), np.nanpercentile(col('te'), 90)))
    print('   => the per-station product overcounts information by ~tau_eff x.')
    print('   => an honest emission should temper log-lik by 1/tau_eff ~ 1/%.0f'
          % np.nanmedian(col('te')))

    print('\n=== H3: is the lateral<->typewell map the IDENTITY? ===')
    for k, lab in (('r2_id', 'R2 identity (incumbent)'), ('r2_heelaff', 'R2 heel-fitted affine (LEGAL)'),
                   ('r2_orcaff', 'R2 oracle-fitted affine (CEILING)')):
        v = col(k)
        print('   %-32s med=%7.4f  p10=%7.4f  p90=%7.4f  frac<=0 %.3f'
              % (lab, np.nanmedian(v), np.nanpercentile(v, 10), np.nanpercentile(v, 90),
                 float((v <= 0).mean())))
    print('   oracle affine GAIN          med=%.3f  p10=%.3f p90=%.3f  (1.0 => identity ok)'
          % (np.nanmedian(col('gain')), np.nanpercentile(col('gain'), 10),
             np.nanpercentile(col('gain'), 90)))

    print('\n=== H4: should the LATERAL GR be smoothed before matching? ===')
    S = np.array([r['sm_r2'] for r in rows], float)
    print('   %-10s %10s %10s' % ('smooth ft', 'med R2', 'mean R2'))
    for i, w in enumerate(SM):
        print('   %-10d %10.4f %10.4f' % (w, np.nanmedian(S[:, i]), np.nanmean(S[:, i])))

    print('\n=== H5: does the HEEL residual predict the SUFFIX residual? (learnable gate) ===')
    a = col('heel_res'); b = col('orc')
    m = np.isfinite(a) & np.isfinite(b)
    print('   corr(heel_resid_sd, suffix_oracle_resid_sd) = %.3f  (n=%d)'
          % (float(np.corrcoef(a[m], b[m])[0, 1]), int(m.sum())))
    c = col('r2_id')
    m2 = np.isfinite(a) & np.isfinite(c)
    print('   corr(heel_resid_sd, suffix R2_identity)     = %.3f' % float(np.corrcoef(a[m2], c[m2])[0, 1]))


if __name__ == '__main__':
    main()
