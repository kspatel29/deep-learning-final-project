#!/usr/bin/env python
"""TASK 1b: does s_surf add ANYTHING on top of the incumbent?

The standalone weighted-mean test (task1) mixes candidates that are PF *modes*,
so it is partly apples-to-oranges vs the incumbent (a within-PF posterior mean
over 128 seeds).  The fair residual question: blend incumbent with an
s_surf-weighted mean and sweep the mixing weight.  lam=0 -> incumbent exactly.

If NO lam>0 beats 10.1420, s_surf carries no information the incumbent lacks.
NOTE: any interior optimum here is IN-SAMPLE (tuned on the eval set) and is an
UPPER BOUND on the achievable gain, not a result.
"""
import numpy as np, json
from scipy.stats import rankdata

SIGMA = 0.0064
REPRO = '/home/hice1/kpatel3009/scratch/rogii/repro/'

dg = np.load(REPRO + 'dipselect_diag.npz', allow_pickle=True)
D = {k: dg[k] for k in dg.files}
mm = np.load(REPRO + 'multimodal_candidates.npz', allow_pickle=True)
M = {k: mm[k] for k in ['wids', 'pred', 'truth', 'rmse']}
midx = {w: i for i, w in enumerate(M['wids'])}
res = []
for i, w in enumerate(D['wids']):
    j = midx[w]
    res.append(dict(wid=w, r_hat=float(D['r_hat'][i]), n_ev=int(D['n_ev'][i]),
                    rmse=np.asarray(D['rmse'][i], float),
                    s_surf=np.asarray(D['s_surf'][i], float),
                    realised=np.asarray(D['realised'][i], float),
                    pred=np.asarray(M['pred'][j], np.float32),
                    truth=np.asarray(M['truth'][j], np.float32)))
del dg, mm, D, M
N = sum(r['n_ev'] for r in res)
print('joined %d wells' % len(res), flush=True)


def pooled(preds):
    sse = sum(float(np.sum((np.asarray(p, np.float64) - np.asarray(r['truth'], np.float64)) ** 2))
              for r, p in zip(res, preds))
    return float(np.sqrt(sse / N))


def band(r, tol):
    if not np.isfinite(r['r_hat']):
        return np.arange(len(r['rmse']))
    d = np.abs(r['realised'] - r['r_hat'])
    m = d <= tol * SIGMA
    return np.flatnonzero(m) if m.any() else np.array([int(np.argmin(d))])


def wmean(r, tol, T):
    idx = band(r, tol)
    s = r['s_surf'][idx]
    g = np.isfinite(s)
    if g.sum() == 0:
        return r['pred'][0]
    idx, s = idx[g], s[g]
    w = np.exp((s - s.max()) / T)
    w /= w.sum()
    return (w[:, None] * np.asarray(r['pred'][idx], np.float64)).sum(0)


inc = pooled([r['pred'][0] for r in res])
print('incumbent = %.4f  %s' % (inc, 'OK' if abs(inc - 10.1420) < 5e-4 else '*** MISMATCH ***'))
assert abs(inc - 10.1420) < 5e-4

print('\n=== SHRINKAGE: (1-lam)*incumbent + lam*[s_surf-weighted mean] ===')
print('    lam=0 is the incumbent by construction. FULL SWEEP, in-sample.')
out = {}
for tol, T in [(1.0, 8), (2.0, 8), (2.0, 16), (3.0, 16), (3.0, 32), (99.0, 32)]:
    inner = [wmean(r, tol, T) for r in res]
    line = '  band=%-5s T=%-4s |' % (tol, T)
    for lam in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
        p = pooled([(1 - lam) * np.asarray(r['pred'][0], np.float64) + lam * q
                    for r, q in zip(res, inner)])
        out['band%s_T%s_lam%s' % (tol, T, lam)] = p
        line += ' lam%.2f=%7.4f' % (lam, p)
    print(line, flush=True)

# Does s_surf rank the incumbent itself well? If the incumbent is already the
# s_surf-best candidate, s_surf is redundant with what the PF already knows.
rk, n = [], []
for r in res:
    s = r['s_surf']
    g = np.isfinite(s)
    if g.sum() < 4:
        continue
    rk.append(float((rankdata(-s[g])[np.argmax(np.flatnonzero(g) == 0)]) if g[0] else np.nan))
    n.append(int(g.sum()))
rk = np.array([x for x in rk if np.isfinite(x)])
print('\n=== where does the INCUMBENT candidate rank by s_surf (1=best)? ===')
print('   median rank %.0f of median %.0f candidates; incumbent is s_surf-best in %.1f%% of wells'
      % (np.median(rk), np.median(n), 100 * np.mean(rk == 1)))

# per-well true RMSE of incumbent vs the s_surf-best in-band candidate
d0 = np.array([r['rmse'][0] for r in res])
db = []
for r in res:
    idx = band(r, 1.0)
    s = np.where(np.isfinite(r['s_surf'][idx]), r['s_surf'][idx], -1e18)
    db.append(r['rmse'][idx[np.argmax(s)]])
db = np.array(db)
print('   incumbent per-well RMSE: median %.2f  mean %.2f' % (np.median(d0), d0.mean()))
print('   s_surf-best in-band    : median %.2f  mean %.2f  (better in %.1f%% of wells)'
      % (np.median(db), db.mean(), 100 * np.mean(db < d0)))

json.dump(out, open(REPRO + 'task1b_shrink.json', 'w'), indent=1)
print('\nwrote ' + REPRO + 'task1b_shrink.json')
