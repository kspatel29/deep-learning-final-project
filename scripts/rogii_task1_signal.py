#!/usr/bin/env python
"""TASK 1: is the rho=-0.82 s_surf signal fine-grained, or just garbage-separation?

SIGN CONVENTION (verified from rogii_dipselect.py:98):
    s_surf = -sqrt(mean((pred - tvt_surf)^2))   -> HIGHER s_surf = BETTER (less misfit).
So 'softmax over -s_surf' in the brief == softmax over s_surf here (weights ~ exp(s_surf/T)).
All scores are inference-legal; truth is used ONLY for scoring/labels.
"""
import numpy as np, json, sys
from scipy.stats import spearmanr, rankdata

SIGMA = 0.0064
REPRO = '/home/hice1/kpatel3009/scratch/rogii/repro/'
rng = np.random.default_rng(0)

# ---- hoist ALL npz reads out of loops (known perf bug: NpzFile is non-caching)
dg = np.load(REPRO + 'dipselect_diag.npz', allow_pickle=True)
D = {k: dg[k] for k in dg.files}
mm = np.load(REPRO + 'multimodal_candidates.npz', allow_pickle=True)
M = {k: mm[k] for k in ['wids', 'pred', 'truth', 'rmse']}
print('loaded npz', flush=True)

midx = {w: i for i, w in enumerate(M['wids'])}
res = []
for i, w in enumerate(D['wids']):
    j = midx[w]
    r = dict(wid=w, r_hat=float(D['r_hat'][i]), n_ev=int(D['n_ev'][i]),
             rmse=np.asarray(D['rmse'][i], float), s_surf=np.asarray(D['s_surf'][i], float),
             realised=np.asarray(D['realised'][i], float),
             pred=np.asarray(M['pred'][j], np.float32), truth=np.asarray(M['truth'][j], np.float32))
    assert len(r['rmse']) == r['pred'].shape[0], w
    assert np.allclose(r['rmse'], np.asarray(M['rmse'][j], float), atol=1e-6), w
    res.append(r)
del dg, mm, D, M
print('joined %d wells; median cands=%.0f' % (len(res), np.median([len(r['rmse']) for r in res])), flush=True)


def pooled_from_preds(preds):
    # accumulate SSE in float64 regardless of the float32 storage
    sse = sum(float(np.sum((np.asarray(p, np.float64) - np.asarray(r['truth'], np.float64)) ** 2))
              for r, p in zip(res, preds))
    return float(np.sqrt(sse / sum(r['n_ev'] for r in res)))


def pooled_from_idx(picks):
    sse = sum(float(r['rmse'][p] ** 2 * r['n_ev']) for r, p in zip(res, picks))
    return float(np.sqrt(sse / sum(r['n_ev'] for r in res)))


# =================== GATE: reproduce incumbent + oracle ====================
inc = pooled_from_preds([r['pred'][0] for r in res])
inc2 = pooled_from_idx([0] * len(res))
orc = pooled_from_idx([int(np.argmin(r['rmse'])) for r in res])
print('\n=== HARNESS GATE ===')
print('  incumbent (pred[0], from preds) = %.4f  (must be 10.1420) %s'
      % (inc, 'OK' if abs(inc - 10.1420) < 5e-4 else '*** MISMATCH ***'))
print('  incumbent (from rmse[0])        = %.4f' % inc2)
print('  oracle (argmin true rmse)       = %.4f  (must be  4.4936) %s'
      % (orc, 'OK' if abs(orc - 4.4936) < 5e-4 else '*** MISMATCH ***'))
if not (abs(inc - 10.1420) < 5e-4 and abs(orc - 4.4936) < 5e-4):
    print('HARNESS BROKEN -- refusing to report numbers')
    sys.exit(1)


def band(r, tol):
    if not np.isfinite(r['r_hat']):
        return np.arange(len(r['rmse']))
    d = np.abs(r['realised'] - r['r_hat'])
    m = d <= tol * SIGMA
    return np.flatnonzero(m) if m.any() else np.array([int(np.argmin(d))])


def boot_ci(v, n=4000):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return (np.nan, np.nan)
    b = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(n)]
    return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


# =================== 1. rho restriction sweep =============================
print('\n=== 1. Spearman rho(true RMSE, s_surf) under restriction ===')
print('   (s_surf higher=better => USEFUL signal means rho NEGATIVE)')
print('   %-36s %6s %8s %8s %6s %22s'
      % ('restriction', 'nWell', 'meanRho', 'medRho', 'medN', '95% CI (mean)'))
rows = {}


def rho_under(subset_fn, name):
    rr, ns = [], []
    for r in res:
        idx = band(r, 1.0)
        idx = idx[np.isfinite(r['s_surf'][idx])]
        idx = subset_fn(r, idx)
        if len(idx) < 4:
            continue
        rm, ss = r['rmse'][idx], r['s_surf'][idx]
        if len(np.unique(ss)) < 3 or len(np.unique(rm)) < 3:
            continue
        rho = spearmanr(rm, ss).correlation
        if np.isfinite(rho):
            rr.append(rho)
            ns.append(len(idx))
    if not rr:
        print('   %-36s   (no wells qualify)' % name)
        return []
    lo, hi = boot_ci(rr)
    print('   %-36s %6d %8.3f %8.3f %6.0f   [%6.3f, %6.3f]'
          % (name, len(rr), np.mean(rr), np.median(rr), np.median(ns), lo, hi))
    rows[name] = dict(n_wells=len(rr), mean=float(np.mean(rr)), median=float(np.median(rr)),
                      med_n=float(np.median(ns)), ci=[lo, hi])
    return rr


def topk(k):
    def f(r, idx):
        if len(idx) <= k:
            return idx
        return idx[np.argsort(-r['s_surf'][idx])[:k]]
    return f


rho_under(lambda r, i: i, 'in-band, ALL candidates')
for k in (50, 25, 10, 5):
    rho_under(topk(k), 'in-band, top-%d by s_surf' % k)
rho_under(lambda r, i: i[r['rmse'][i] < 10.0], 'in-band, true RMSE < 10ft (good only)')
rho_under(lambda r, i: i[r['rmse'][i] < 6.0], 'in-band, true RMSE < 6ft (tighter)')

# =================== 2. AUC for identifying the oracle-best ===============
print('\n=== 2. AUC of s_surf for finding the BEST candidate among in-band ===')
print('   (0.5 = no signal / coin flip; 1.0 = perfect)')


def auc_for(label_fn, name, k=None):
    a = []
    for r in res:
        idx = band(r, 1.0)
        idx = idx[np.isfinite(r['s_surf'][idx])]
        if k is not None and len(idx) > k:
            idx = idx[np.argsort(-r['s_surf'][idx])[:k]]
        if len(idx) < 4:
            continue
        y = label_fn(r, idx)
        if y.sum() == 0 or y.sum() == len(y):
            continue
        rk = rankdata(r['s_surf'][idx])
        npos, nneg = int(y.sum()), int((~y).sum())
        a.append((rk[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    if not a:
        print('   %-42s (no wells qualify)' % name)
        return []
    lo, hi = boot_ci(a)
    print('   %-42s nWell=%3d  meanAUC=%.3f  medAUC=%.3f  95%%CI=[%.3f, %.3f]'
          % (name, len(a), np.mean(a), np.median(a), lo, hi))
    rows['AUC ' + name] = dict(n_wells=len(a), mean=float(np.mean(a)), ci=[lo, hi])
    return a


auc_for(lambda r, i: r['rmse'][i] == r['rmse'][i].min(), 'oracle-best (1 positive)')
auc_for(lambda r, i: np.isin(np.arange(len(i)), np.argsort(r['rmse'][i])[:3]), 'top-3 by true RMSE')
auc_for(lambda r, i: r['rmse'][i] <= np.percentile(r['rmse'][i], 25), 'best quartile by true RMSE')
auc_for(lambda r, i: r['rmse'][i] == r['rmse'][i].min(), 'oracle-best, WITHIN top-10 by s_surf', k=10)

# =================== 3. the estimator that matters: WEIGHTED MEAN =========
print('\n=== 3. pooled RMSE of s_surf-WEIGHTED MEAN over in-band candidates ===')
print('   weights w ~ exp(s_surf / T)  (s_surf higher=better; T in ft). FULL SWEEP.')
print('   incumbent control = %.4f ; oracle (illegal) = %.4f' % (inc, orc))
print('\n   %-8s' % 'T(ft)' + ''.join('%10s' % ('band%.1fs' % t) for t in (1.0, 1.5, 2.0, 3.0))
      + '%10s' % 'ALLpool')


def wmean(r, idx, T):
    s = r['s_surf'][idx]
    g = np.isfinite(s)
    if g.sum() == 0:
        return r['pred'][0]
    idx, s = idx[g], s[g]
    w = np.exp((s - s.max()) / T)
    w = w / w.sum()
    return (w[:, None] * r['pred'][idx]).sum(0)


grid = {}
for T in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64):
    line = '   %-8s' % T
    for tol in (1.0, 1.5, 2.0, 3.0):
        p = pooled_from_preds([wmean(r, band(r, tol), T) for r in res])
        grid['T%s_band%s' % (T, tol)] = p
        line += '%10.4f' % p
    p = pooled_from_preds([wmean(r, np.arange(len(r['rmse'])), T) for r in res])
    grid['T%s_all' % T] = p
    line += '%10.4f' % p
    print(line, flush=True)

print('\n   references (uniform mean, no s_surf weighting):')
for tol in (1.0, 1.5, 2.0, 3.0):
    v = pooled_from_preds([r['pred'][band(r, tol)].mean(0) for r in res])
    grid['uniform_band%s' % tol] = v
    print('     uniform mean in band %.1f sigma : %.4f' % (tol, v))
v = pooled_from_preds([r['pred'].mean(0) for r in res])
grid['uniform_all'] = v
print('     uniform mean over WHOLE pool     : %.4f' % v)


def argmax_ssurf(r):
    idx = band(r, 1.0)
    s = np.where(np.isfinite(r['s_surf'][idx]), r['s_surf'][idx], -1e18)
    return int(idx[np.argmax(s)])


v = pooled_from_idx([argmax_ssurf(r) for r in res])
grid['argmax_ssurf_band1'] = v
print('     argmax s_surf in band 1.0 sigma  : %.4f' % v)

json.dump(dict(incumbent=inc, oracle=orc, rho=rows, wmean_grid=grid),
          open(REPRO + 'task1_signal.json', 'w'), indent=1)
print('\nwrote ' + REPRO + 'task1_signal.json')
