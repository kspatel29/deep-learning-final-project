"""Quantify the single biggest lever: rescue catastrophic wrong-branch wells.
Offline (no PF rerun) using saved A_selector predictions + reloaded geometry.

Candidate T_geo = pure geometric extrapolation of U=TVT+Z from the VISIBLE HEEL
(robust poly of U vs normalized MD), independent of GR-matching. For wells where
the PF selector locks onto the wrong GR branch, T_geo disagrees strongly and is
usually right. Test disagreement-gated fallback (a light stand-in for the
notebook's visible-prefix / bimodal machinery)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R

d = np.load('/home/hice1/kpatel3009/scratch/rogii/repro/repro_full_preds.npz', allow_pickle=True)
wids, cfgs, preds, truths = d['wids'], d['cfgs'], d['preds'], d['truths']
sel = {}; tru = {}
for w, c, p, t in zip(wids, cfgs, preds, truths):
    if c == 'A_selector':
        sel[w] = np.asarray(p, float); tru[w] = np.asarray(t, float)

ds = load_dataset(data_root(), 'train')

def robfit(s, y, deg):
    if len(s) < deg + 2:
        c = np.polyfit(s, y, 1)
        return c
    c = np.polyfit(s, y, deg)
    for _ in range(4):
        r = y - np.polyval(c, s)
        sc = np.median(np.abs(r)) * 1.4826 + 1e-6
        c = np.polyfit(s, y, deg, w=1.0/(1.0+(r/(2.0*sc))**2))
    return c

def geo_extrap(wd, deg=2):
    hw = wd.features
    tin = hw['TVT_input'].to_numpy(float)
    md = hw['MD'].to_numpy(float); z = hw['Z'].to_numpy(float)
    heel = np.isfinite(tin); ev = ~heel
    if heel.sum() < 20:
        return None
    md0 = md[heel][-1]; mdend = md.max()
    s = (md - md0) / max(mdend - md0, 1e-6)
    U = tin + z  # on heel
    c = robfit(s[heel], U[heel], deg)
    U_ev = np.polyval(c, s[ev])
    return U_ev - z[ev]

def pooled(items):
    sse = sum(float(np.sum((p-t)**2)) for p, t in items); n = sum(len(t) for _, t in items)
    return np.sqrt(sse/n)

# strategies
strat = {k: [] for k in ['selector','geo2','geo3','gate_geo','gate_blend','minGRerr']}
for w in sel:
    wd = ds[w]; t = tru[w]; ps = sel[w]
    hw = wd.features; ev = ~np.isfinite(hw['TVT_input'].to_numpy(float))
    g2 = geo_extrap(wd, 2); g3 = geo_extrap(wd, 3)
    if g2 is None:
        continue
    strat['selector'].append((ps, t))
    strat['geo2'].append((g2, t))
    strat['geo3'].append((g3, t))
    # disagreement gate: if selector strays far from geometric extrapolation -> use geo
    disag = np.median(np.abs(ps - g2))
    if disag > 12.0:
        strat['gate_geo'].append((g2, t))
        strat['gate_blend'].append((0.5*ps+0.5*g2, t))
    else:
        strat['gate_geo'].append((ps, t))
        strat['gate_blend'].append((ps, t))

print('=== pooled RMSE (773 wells, offline geometric rescue) ===')
for k in ['selector','geo2','geo3','gate_geo','gate_blend']:
    if strat[k]:
        print(f'  {k:12s}: {pooled(strat[k]):.3f}  (n={len(strat[k])})')

# how many wells does the gate touch, and their before/after
touched = 0; before = []; after = []
for w in sel:
    wd = ds[w]; t = tru[w]; ps = sel[w]
    g2 = geo_extrap(wd, 2)
    if g2 is None: continue
    if np.median(np.abs(ps - g2)) > 12.0:
        touched += 1
        before.append(np.sqrt(np.mean((ps-t)**2)))
        after.append(np.sqrt(np.mean((g2-t)**2)))
before=np.array(before); after=np.array(after)
print(f'\n=== gate touches {touched} wells ===')
print(f'  those wells: selector rmse mean={before.mean():.2f} median={np.median(before):.2f}')
print(f'               geo2     rmse mean={after.mean():.2f} median={np.median(after):.2f}')
print(f'  gate helped on {int((after<before).sum())}/{touched} wells')
