"""Test formation-contact reconstruction (EGFDU + other tops) on the tail wells.
Branch-independent: TVT reconstructed from a geological surface column, with the
vertical offset fit on the HEEL only (no suffix truth). Uses FORMATION TOPS, which
the task forbids -- run purely to quantify the rescue ceiling and prove the tail is
only fixable via formation markers (a leakage vector in our CV)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
from tvt.io import load_dataset, data_root

d = np.load('/home/hice1/kpatel3009/scratch/rogii/repro/repro_full_preds.npz', allow_pickle=True)
wids, cfgs, preds, truths = d['wids'], d['cfgs'], d['preds'], d['truths']
base = {}; tru = {}
for w, c, p, t in zip(wids, cfgs, preds, truths):
    if c == 'B_sel_proj':
        base[w] = np.asarray(p, float); tru[w] = np.asarray(t, float)
ds = load_dataset(data_root(), 'train')
tail = [w for w in base if np.sqrt(np.mean((base[w] - tru[w]) ** 2)) > 15]
REFS = ['EGFDU', 'ANCC', 'ASTNU', 'ASTNL', 'EGFDL', 'BUDA']


def contact_pred(hw, tw, ref_col):
    if ref_col not in hw.columns:
        return None
    tw_g = tw.dropna(subset=['Geology', 'TVT']) if {'Geology', 'TVT'}.issubset(tw.columns) else None
    if tw_g is None:
        return None
    rv = tw_g.loc[tw_g['Geology'].astype(str) == ref_col, 'TVT']
    if rv.empty:
        return None
    ref_tvt = float(rv.min())
    z = hw['Z'].to_numpy(float); f = hw[ref_col].to_numpy(float)
    raw = ref_tvt - (z - f)
    tin = hw['TVT_input'].to_numpy(float)
    heel = np.isfinite(tin) & np.isfinite(raw)
    if heel.sum() < 40:
        return None
    offset = float(np.nanmean(tin[heel] - raw[heel]))   # offset fit on HEEL only
    return raw + offset


n_rescue = 0
best_per = {}
for w in tail:
    wd = ds[w]; hw = wd.features.reset_index(drop=True); tw = wd.typewell
    b = base[w]; t = tru[w]
    ev = ~np.isfinite(hw['TVT_input'].to_numpy(float))
    br = np.sqrt(np.mean((b - t) ** 2))
    best = (br, 'base')
    for ref in REFS:
        p = contact_pred(hw, tw, ref)
        if p is None:
            continue
        pe = p[np.flatnonzero(ev)]
        if not np.all(np.isfinite(pe)):
            continue
        r = np.sqrt(np.mean((pe - t) ** 2))
        if r < best[0]:
            best = (float(r), ref)
    best_per[w] = best
    if best[1] != 'base' and best[0] < br - 3:
        n_rescue += 1

print('tail wells:', len(tail))
print('rescued (>3ft better) by a formation contact (heel-offset):', n_rescue)
impr = [(w, np.sqrt(np.mean((base[w]-tru[w])**2)), best_per[w][0], best_per[w][1]) for w in tail]
impr.sort(key=lambda x: -(x[1]-x[2]))
print('\n%-10s %7s %7s  %s' % ('well', 'base', 'contact', 'ref'))
for w, br, cr, ref in impr[:25]:
    print('%-10s %7.1f %7.1f  %s' % (w, br, cr, ref))

# pooled if we switch every tail well to its best contact (oracle ref choice)
sse = 0.0; n = 0
for w in base:
    b = base[w]; t = tru[w]; sse += np.sum((b - t) ** 2); n += len(t)
bp = np.sqrt(sse / n)
sse2 = 0.0
for w in base:
    b = base[w].copy(); t = tru[w]
    if w in tail:
        r, ref = best_per[w]
        if ref != 'base':
            hw = ds[w].features.reset_index(drop=True); tw = ds[w].typewell
            ev = np.flatnonzero(~np.isfinite(hw['TVT_input'].to_numpy(float)))
            p = contact_pred(hw, tw, ref)
            b[:] = p[ev]
    sse2 += np.sum((b - t) ** 2)
print('\nbase pooled=%.3f ; tail->best-contact(oracle ref)=%.3f' % (bp, np.sqrt(sse2 / n)))
