#!/usr/bin/env python
"""TASK 1c: the shrinkage gain (10.142 -> ~9.57) -- is it s_surf, or just ensembling?

Shrinking the incumbent toward ANY semi-independent predictor reduces variance.
So the gain is only attributable to s_surf if s_surf-weighting beats matched
controls that contain ZERO surface information:
   - uniform mean over the same band        (no scoring at all)
   - RANDOM-weighted mean over the same band (pure noise weights)
   - score_gr-weighted mean                  (the PF's own GR likelihood)
All at MATCHED lam. Also: 5-fold CV over wells so lam/T/band are chosen
OUT-OF-SAMPLE -- the in-sample sweep is an upper bound, not a result.
"""
import numpy as np, json

SIGMA = 0.0064
REPRO = '/home/hice1/kpatel3009/scratch/rogii/repro/'
rng = np.random.default_rng(0)

dg = np.load(REPRO + 'dipselect_diag.npz', allow_pickle=True)
D = {k: dg[k] for k in dg.files}
mm = np.load(REPRO + 'multimodal_candidates.npz', allow_pickle=True)
M = {k: mm[k] for k in ['wids', 'pred', 'truth', 'rmse', 'score_gr']}
midx = {w: i for i, w in enumerate(M['wids'])}
res = []
for i, w in enumerate(D['wids']):
    j = midx[w]
    res.append(dict(wid=w, r_hat=float(D['r_hat'][i]), n_ev=int(D['n_ev'][i]),
                    rmse=np.asarray(D['rmse'][i], float),
                    s_surf=np.asarray(D['s_surf'][i], float),
                    score_gr=np.asarray(M['score_gr'][j], float),
                    realised=np.asarray(D['realised'][i], float),
                    pred=np.asarray(M['pred'][j], np.float32),
                    truth=np.asarray(M['truth'][j], np.float32)))
del dg, mm, D, M
print('joined %d wells' % len(res), flush=True)


def sse_of(r, p):
    return float(np.sum((np.asarray(p, np.float64) - np.asarray(r['truth'], np.float64)) ** 2))


def pooled_sub(sub, preds):
    return float(np.sqrt(sum(sse_of(r, p) for r, p in zip(sub, preds)) / sum(r['n_ev'] for r in sub)))


def band(r, tol):
    if not np.isfinite(r['r_hat']):
        return np.arange(len(r['rmse']))
    d = np.abs(r['realised'] - r['r_hat'])
    m = d <= tol * SIGMA
    return np.flatnonzero(m) if m.any() else np.array([int(np.argmin(d))])


def inner_pred(r, tol, T, mode):
    idx = band(r, tol)
    P = np.asarray(r['pred'][idx], np.float64)
    if mode == 'uniform':
        return P.mean(0)
    if mode == 'random':
        w = rng.random(len(idx))
        return ((w / w.sum())[:, None] * P).sum(0)
    s = r[{'s_surf': 's_surf', 'gr': 'score_gr'}[mode]][idx]
    g = np.isfinite(s)
    if g.sum() == 0:
        return np.asarray(r['pred'][0], np.float64)
    P, s = P[g], s[g]
    if mode == 'gr':  # score_gr is a log-lik on its own scale; standardise it
        sd = s.std()
        s = (s - s.mean()) / (sd if sd > 1e-12 else 1.0)
    w = np.exp((s - s.max()) / T)
    w /= w.sum()
    return (w[:, None] * P).sum(0)


inc = pooled_sub(res, [r['pred'][0] for r in res])
print('incumbent = %.4f  %s' % (inc, 'OK' if abs(inc - 10.1420) < 5e-4 else '*** MISMATCH ***'))
assert abs(inc - 10.1420) < 5e-4

print('\n=== A. ABLATION at MATCHED band/lam: does s_surf beat no-information controls? ===')
print('   inner = mean over band 2.0 sigma, weighted by <mode>; blend (1-lam)*inc + lam*inner')
print('   %-10s' % 'mode' + ''.join('%9s' % ('lam%.2f' % l) for l in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)))
tab = {}
for mode, T in [('s_surf', 8), ('gr', 1.0), ('uniform', None), ('random', None)]:
    inner = [inner_pred(r, 2.0, T, mode) for r in res]
    line = '   %-10s' % mode
    for lam in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
        p = pooled_sub(res, [(1 - lam) * np.asarray(r['pred'][0], np.float64) + lam * q
                             for r, q in zip(res, inner)])
        tab['%s_lam%s' % (mode, lam)] = p
        line += '%9.4f' % p
    print(line, flush=True)

print('\n=== B. 5-fold CV over wells: pick (band,T,lam) on TRAIN, score on TEST ===')
print('   This is the honest number. Grid searched per fold, no eval-set tuning.')
GRID = [(tol, T, lam) for tol in (1.0, 2.0, 3.0, 99.0) for T in (4, 8, 16, 32)
        for lam in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4)]
cache = {}
for tol in (1.0, 2.0, 3.0, 99.0):
    for T in (4, 8, 16, 32):
        cache[(tol, T)] = [inner_pred(r, tol, T, 's_surf') for r in res]
print('   cached %d inner-pred grids' % len(cache), flush=True)

order = rng.permutation(len(res))
folds = np.array_split(order, 5)
for mode in ('s_surf', 'uniform'):
    if mode == 'uniform':
        for tol in (1.0, 2.0, 3.0, 99.0):
            for T in (4, 8, 16, 32):
                cache[(tol, T)] = [inner_pred(r, tol, None, 'uniform') for r in res]
    test_sse, test_n, picks = 0.0, 0, []
    for f in folds:
        te = set(f.tolist())
        tr = [i for i in range(len(res)) if i not in te]
        best, bp = None, None
        for (tol, T, lam) in GRID:
            inner = cache[(tol, T)]
            p = pooled_sub([res[i] for i in tr],
                           [(1 - lam) * np.asarray(res[i]['pred'][0], np.float64) + lam * inner[i]
                            for i in tr])
            if best is None or p < best:
                best, bp = p, (tol, T, lam)
        tol, T, lam = bp
        picks.append(bp)
        inner = cache[(tol, T)]
        for i in f:
            q = (1 - lam) * np.asarray(res[i]['pred'][0], np.float64) + lam * inner[i]
            test_sse += sse_of(res[i], q)
            test_n += res[i]['n_ev']
    print('   %-8s CV-test pooled = %.4f   (incumbent %.4f)   per-fold picks: %s'
          % (mode, np.sqrt(test_sse / test_n), inc, picks), flush=True)

json.dump(tab, open(REPRO + 'task1c_ablate.json', 'w'), indent=1)
print('\nwrote ' + REPRO + 'task1c_ablate.json')
