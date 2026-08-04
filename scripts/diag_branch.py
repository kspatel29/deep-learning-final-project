"""Diagnose whether the wrong-branch tail is a self-contained-fixable datum shift.
For each tail well (base RMSE>15):
  - oracle_shift  = argmin_D RMSE(base+D, truth), D in [-60,60]  (is it a pure shift?)
  - resid@oracle  = RMSE(base+oracle_shift, truth)               (small => pure shift)
  - heel_shift    = argmin over GR-misfit candidates using ONLY the heel to pick
  - does the HEEL GR landscape's chosen shift match the oracle sign/magnitude?
Self-contained: heel GR (calibrated) + typewell only.
"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R

d = np.load('/home/hice1/kpatel3009/scratch/rogii/repro/repro_full_preds.npz', allow_pickle=True)
wids, cfgs, preds, truths = d['wids'], d['cfgs'], d['preds'], d['truths']
base = {}; tru = {}
for w, c, p, t in zip(wids, cfgs, preds, truths):
    if c == 'B_sel_proj':
        base[w] = np.asarray(p, float); tru[w] = np.asarray(t, float)
ds = load_dataset(data_root(), 'train')
tail = [w for w in base if np.sqrt(np.mean((base[w] - tru[w]) ** 2)) > 15]
print('tail wells:', len(tail))


def tw_arrays(tw):
    s = tw.sort_values('TVT')
    return s['TVT'].to_numpy(float), s['GR'].fillna(s['GR'].mean()).to_numpy(float)


def heel_cal(hw, tw_tvt, tw_gr):
    tvt_in = hw['TVT_input'].to_numpy(float)
    gr = hw['GR'].interpolate(limit_direction='both').to_numpy(float)
    heel = np.isfinite(tvt_in) & np.isfinite(gr)
    if heel.sum() < 40:
        return None
    ref = np.interp(tvt_in[heel], tw_tvt, tw_gr)
    A = np.column_stack([ref, np.ones_like(ref)])
    try:
        a, b = np.linalg.lstsq(A, gr[heel], rcond=None)[0]
    except Exception:
        return None
    if not (0.25 <= a <= 4.0):
        a, b = 1.0, 0.0
    cal_heel = (gr[heel] - b) / max(a, 1e-9) - ref
    s = np.nanmedian(np.abs(cal_heel - np.nanmedian(cal_heel))) * 1.4826
    return a, b, float(max(s, 8.0))


def Jscan(gr_cal, path_tvt, tw_tvt, tw_gr, s, drange=60, dstep=0.5):
    ds_ = np.arange(-drange, drange + 1e-9, dstep)
    ok = np.isfinite(gr_cal) & np.isfinite(path_tvt)
    J = []
    for dd in ds_:
        pg = np.interp(path_tvt[ok] + dd, tw_tvt, tw_gr)
        z = np.clip((gr_cal[ok] - pg) / s, -6, 6)
        J.append(float(np.mean(z * z)))
    return ds_, np.array(J)


rows = []
for w in tail:
    wd = ds[w]; hw = wd.features.reset_index(drop=True); tw = wd.typewell
    b = base[w]; t = tru[w]
    tvt_in = hw['TVT_input'].to_numpy(float)
    ev = ~np.isfinite(tvt_in); ev_idx = np.flatnonzero(ev)
    # oracle constant shift on suffix
    Ds = np.arange(-60, 60.01, 0.5)
    rr = [np.sqrt(np.mean((b + dd - t) ** 2)) for dd in Ds]
    oshift = Ds[int(np.argmin(rr))]; oresid = float(np.min(rr))
    base_rmse = float(np.sqrt(np.mean((b - t) ** 2)))
    tw_tvt, tw_gr = tw_arrays(tw)
    cal = heel_cal(hw, tw_tvt, tw_gr)
    heel_shift = np.nan; heel_pick_resid = np.nan; suf_argminD = np.nan
    if cal is not None:
        a, bb, s = cal
        gr = hw['GR'].interpolate(limit_direction='both').to_numpy(float)
        gr_cal = (gr - bb) / max(a, 1e-9)
        # HEEL landscape: score shifts of the base path on the HEEL rows only
        heel_mask = np.isfinite(tvt_in)
        # build a full-length base path: known heel + base suffix
        path = tvt_in.copy(); path[ev_idx] = b
        _, Jh = Jscan(gr_cal[heel_mask], path[heel_mask], tw_tvt, tw_gr, s)
        Dscan = np.arange(-60, 60.01, 0.5)
        heel_shift = float(Dscan[int(np.argmin(Jh))])
        heel_pick_resid = float(np.sqrt(np.mean((b + heel_shift - t) ** 2)))
        # SUFFIX landscape (oracle GR, not allowed but for diagnosis)
        _, Js = Jscan(gr_cal[ev], b, tw_tvt, tw_gr, s)
        suf_argminD = float(Dscan[int(np.argmin(Js))])
    rows.append((w, base_rmse, oshift, oresid, heel_shift, heel_pick_resid, suf_argminD))

print('\n%-10s %7s %7s %7s %8s %9s %8s' % ('well', 'base', 'oShift', 'oResid', 'heelSh', 'heelResid', 'sufArgD'))
n_pureshift = 0; n_heel_helps = 0; n_suf_helps = 0
for w, br, os_, ore, hs, hr, sa in rows:
    tag = ''
    if ore < 8: n_pureshift += 1; tag += 'PURE '
    if np.isfinite(hr) and hr < br - 3: n_heel_helps += 1; tag += 'HEELok '
    if np.isfinite(sa) and abs(sa - os_) < 5: n_suf_helps += 1; tag += 'SUFok'
    print('%-10s %7.1f %7.1f %7.1f %8.1f %9.1f %8.1f  %s' % (w, br, os_, ore, hs, hr, sa, tag))

print('\n=== summary over %d tail wells ===' % len(rows))
print('  pure-datum-shift (resid@oracle<8ft): %d' % n_pureshift)
print('  HEEL-picked shift improves >3ft:     %d' % n_heel_helps)
print('  SUFFIX-GR argmin near oracle(<5ft):  %d  (upper bound if we had suffix GR truth)' % n_suf_helps)
# counterfactual pooled if heel-picked shift applied to all tail
sse = 0.0; n = 0
for w in base:
    b = base[w]; t = tru[w]; sse += np.sum((b - t) ** 2); n += len(t)
base_pooled = np.sqrt(sse / n)
sse2 = 0.0
for w in base:
    b = base[w]; t = tru[w]
    if w in tru and np.sqrt(np.mean((b - t) ** 2)) > 15:
        # find this well's heel_shift
        r = [x for x in rows if x[0] == w]
        hs = r[0][4] if r and np.isfinite(r[0][4]) else 0.0
        b = b + hs
    sse2 += np.sum((b - t) ** 2)
print('  base pooled=%.3f ; if heel-shift applied to all tail=%.3f' % (base_pooled, np.sqrt(sse2 / n)))
