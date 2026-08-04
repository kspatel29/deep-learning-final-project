"""TASK 1 -- Is the convex oracle (3.0406) real structure or fitted noise?

PROTOCOL
--------
The convex oracle fits, per well, simplex weights w (>=0, sum=1) over ~89
candidate TVT suffixes against the TRUE TVT on that well's eval rows.  That is
an ILLEGAL bound by construction (it uses the label).  The question here is not
legality but GENERALIZATION: if the fitted weights encode real structure, they
must transfer to rows they were not fitted on.  If 3.04 is fitted noise, the
held-out number collapses toward the incumbent (10.1420).

Splits (per well, over that well's eval rows, which are in MD order):
  rand50   : random 50/50 rows
  md_half  : first half vs second half of the suffix by MD.  THE HONEST ONE --
             a real method must extrapolate FORWARD.  Reported both pooled
             (both directions) and forward-only (fit first -> eval second).
  block200 : alternating 200-row blocks (controls for autocorrelation: rand50
             leaks through neighbouring rows, blocks do not).

Every split is fitted in BOTH directions (fit A eval B, fit B eval A), so the
held-out prediction covers each eval row EXACTLY ONCE -> the pooled held-out
RMSE is over the full 3,783,989-row eval set and is directly comparable to the
in-sample oracle and the incumbent.

Regularization path: ridge on w, lambda = alpha * mean(diag(G)) (scale-free),
alpha swept over a full grid.  Plus a support cap: restrict the pool to the
top-k candidates by the inference-legal score_gr / score_pf before fitting.
FULL PATHS ARE REPORTED -- no best-of.

Contrast: the MODE oracle (pick 1 of ~89) under the identical protocol.
Picking 1 of 89 is ~6.5 bits of fitting; the convex has far more freedom, so
the shrinkage contrast is informative.

Solver: the objective is reparametrised as ||D'w - (t - m)||^2 where
D_i = pred_i - m and m = pool mean (valid because sum w = 1).  This removes the
~hundreds-of-feet common mode and makes the Gram matrix well conditioned.
Minimised by FISTA with exact Euclidean projection onto the simplex
(Duchi et al. 2008).  Gram matrices are built ONCE per (well, split, direction)
and reused across the whole lambda path.

PERF: np.load returns a NON-CACHING NpzFile -- every d['pred'][i] re-decompresses
the entire member.  All members are hoisted out of the loop exactly once.
"""
from __future__ import annotations
import os, sys, time, json, argparse
import numpy as np

NPZ = os.path.expanduser('~/scratch/rogii/repro/multimodal_candidates.npz')
OUT = os.path.expanduser('~/scratch/rogii/repro/task1_convexsplit.json')


# --------------------------------------------------------------------------
# simplex projection + FISTA
# --------------------------------------------------------------------------
def proj_simplex(v):
    """Exact Euclidean projection onto {w >= 0, sum w = 1} (Duchi et al. 2008)."""
    n = v.size
    if n == 1:
        return np.ones(1)
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, n + 1) > (css - 1.0))[0][-1]
    theta = (css[rho] - 1.0) / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def fista_simplex(G, b, lam, n_iter=800, tol=1e-10, w0=None, L0=None):
    """min_w 0.5 w'(G + lam I)w - b'w  s.t.  w in simplex.

    L0 = largest eigenvalue of G, passed in so the eigendecomposition is done
    ONCE per Gram and reused across the whole lambda path: the Lipschitz
    constant of the ridge-augmented problem is exactly eigmax(G) + lam.
    """
    n = G.shape[0]
    if n == 1:
        return np.ones(1)
    A = G + lam * np.eye(n)
    L = (float(np.linalg.eigvalsh(G)[-1]) if L0 is None else float(L0)) + lam
    if not np.isfinite(L) or L <= 0:
        return np.full(n, 1.0 / n)
    w = np.full(n, 1.0 / n) if w0 is None else w0.copy()
    y = w.copy()
    t = 1.0
    for _ in range(n_iter):
        grad = A @ y - b
        w_new = proj_simplex(y - grad / L)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = w_new + ((t - 1.0) / t_new) * (w_new - w)
        d = np.abs(w_new - w).max()
        w, t = w_new, t_new
        if d < tol:
            break
    return w


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------
def make_split(kind, n_ev, rng, block=200):
    """Return boolean mask A (fit set for direction 1). Rows are in MD order."""
    if kind == 'rand50':
        m = np.zeros(n_ev, bool)
        m[rng.choice(n_ev, size=n_ev // 2, replace=False)] = True
        return m
    if kind == 'md_half':
        m = np.zeros(n_ev, bool)
        m[: n_ev // 2] = True          # A = FIRST half by MD
        return m
    if kind == 'block200':
        idx = np.arange(n_ev)
        return ((idx // block) % 2) == 0
    raise ValueError(kind)


# --------------------------------------------------------------------------
# per-well fit
# --------------------------------------------------------------------------
def well_gram(P, t, mask):
    """Build the centred Gram system on rows `mask`.
    Returns G, b, m_ref(rows), D(rows) pieces needed for eval on the complement."""
    m_ref = P.mean(0)                      # pool mean over candidates, per row
    D = P - m_ref[None, :]                 # (n_cand, n_ev)
    r = t - m_ref                          # residual target
    Dm = D[:, mask]
    G = Dm @ Dm.T
    b = Dm @ r[mask]
    return G, b, D, r


def sse_on(D, r, w, mask):
    e = (w @ D[:, mask]) - r[mask]
    return float(e @ e)


def run(args):
    t0 = time.time()
    d = np.load(NPZ, allow_pickle=True)
    # HOIST: NpzFile is non-caching; touch every member exactly once.
    wids = [str(x) for x in d['wids']]
    pred_all = d['pred']
    truth_all = d['truth']
    sgr_all = d['score_gr']
    spf_all = d['score_pf']
    rmse_all = d['rmse']
    print(f'loaded {len(wids)} wells in {time.time()-t0:.1f}s', flush=True)

    if args.n_wells > 0:
        wids_idx = list(range(min(args.n_wells, len(wids))))
    else:
        wids_idx = list(range(len(wids)))

    alphas = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    topks = [3, 5, 10, 20, 0]          # 0 = full pool
    splits = ['rand50', 'md_half', 'block200']

    # accumulators: sse[split][alpha][topk] and row counts
    acc = {s: {f'a{a:g}': {f'k{k}': [0.0, 0.0] for k in topks} for a in alphas}
           for s in splits}
    # forward-only (md_half direction 1 = fit FIRST half, eval SECOND half)
    acc_fwd = {f'a{a:g}': {f'k{k}': [0.0, 0.0] for k in topks} for a in alphas}
    # mode oracle under the same protocol, full pool
    acc_mode = {s: [0.0, 0.0] for s in splits}
    acc_mode_fwd = [0.0, 0.0]
    # in-sample convex (harness check vs 3.0406), uniform, incumbent
    ins = [0.0, 0.0]
    unif = [0.0, 0.0]
    inc = [0.0, 0.0]
    mode_ins = [0.0, 0.0]

    rng = np.random.default_rng(args.seed)
    n_done = 0
    for wi in wids_idx:
        P = np.asarray(pred_all[wi], dtype=np.float64)     # (n_cand, n_ev)
        t = np.asarray(truth_all[wi], dtype=np.float64)
        n_cand, n_ev = P.shape
        if n_ev < 8:
            continue
        sgr = np.asarray(sgr_all[wi], float)
        spf = np.asarray(spf_all[wi], float)

        # ---- reference numbers on the full row set --------------------------
        inc[0] += float(((P[0] - t) ** 2).sum()); inc[1] += n_ev
        wu = np.full(n_cand, 1.0 / n_cand)
        unif[0] += float(((wu @ P - t) ** 2).sum()); unif[1] += n_ev
        Gf, bf, Df, rf = well_gram(P, t, np.ones(n_ev, bool))
        w_ins = fista_simplex(Gf, bf, 0.0, n_iter=args.iters)
        ins[0] += sse_on(Df, rf, w_ins, np.ones(n_ev, bool)); ins[1] += n_ev
        sse_c = ((P - t[None, :]) ** 2).sum(1)
        mode_ins[0] += float(sse_c.min()); mode_ins[1] += n_ev

        # ---- legal top-k candidate subsets ---------------------------------
        gk = np.where(np.isfinite(sgr), sgr, -np.inf)
        order_gr = np.argsort(-gk)
        sub = {}
        for k in topks:
            sub[k] = np.arange(n_cand) if k == 0 else order_gr[: min(k, n_cand)]

        # ---- splits ---------------------------------------------------------
        for s in splits:
            A = make_split(s, n_ev, rng, args.block)
            B = ~A
            if A.sum() < 4 or B.sum() < 4:
                continue
            for di, (fit_m, ev_m) in enumerate(((A, B), (B, A))):
                # mode oracle: pick argmin SSE on fit rows, score on eval rows
                sse_fit = ((P[:, fit_m] - t[fit_m][None, :]) ** 2).sum(1)
                j = int(np.argmin(sse_fit))
                msse = float(((P[j, ev_m] - t[ev_m]) ** 2).sum())
                acc_mode[s][0] += msse; acc_mode[s][1] += int(ev_m.sum())
                if s == 'md_half' and di == 0:
                    acc_mode_fwd[0] += msse; acc_mode_fwd[1] += int(ev_m.sum())

                for k in topks:
                    ix = sub[k]
                    Pk = P[ix]
                    G, b, D, r = well_gram(Pk, t, fit_m)
                    dg = float(np.mean(np.diag(G))) if G.shape[0] else 1.0
                    dg = dg if np.isfinite(dg) and dg > 0 else 1.0
                    L0 = float(np.linalg.eigvalsh(G)[-1]) if G.shape[0] > 1 else 1.0
                    for a in alphas:
                        w = fista_simplex(G, b, a * dg, n_iter=args.iters, L0=L0)
                        e = sse_on(D, r, w, ev_m)
                        ka = acc[s][f'a{a:g}'][f'k{k}']
                        ka[0] += e; ka[1] += int(ev_m.sum())
                        if s == 'md_half' and di == 0:
                            fa = acc_fwd[f'a{a:g}'][f'k{k}']
                            fa[0] += e; fa[1] += int(ev_m.sum())
        n_done += 1
        if n_done % 25 == 0:
            print(f'  {n_done}/{len(wids_idx)} wells  {time.time()-t0:.0f}s', flush=True)

    rm = lambda p: float(np.sqrt(p[0] / p[1])) if p[1] else float('nan')

    out = dict(
        n_wells=n_done,
        eval_rows=int(inc[1]),
        incumbent=rm(inc),
        uniform_weights=rm(unif),
        convex_in_sample=rm(ins),
        mode_in_sample=rm(mode_ins),
        alphas=alphas, topks=topks,
        heldout={s: {a: {k: rm(v) for k, v in ka.items()} for a, ka in acc[s].items()}
                 for s in splits},
        heldout_md_forward={a: {k: rm(v) for k, v in ka.items()} for a, ka in acc_fwd.items()},
        mode_heldout={s: rm(v) for s, v in acc_mode.items()},
        mode_heldout_md_forward=rm(acc_mode_fwd),
    )

    print('\n' + '=' * 78)
    print('TASK 1 -- CONVEX ORACLE SPLIT-HALF GENERALIZATION')
    print('=' * 78)
    print(f"wells={out['n_wells']}  eval_rows={out['eval_rows']}")
    print('\nREFERENCE (full rows, no split):')
    print('  incumbent (rank0, B_sel_proj)        = %.4f' % out['incumbent'])
    print('  uniform weights (no-information)     = %.4f' % out['uniform_weights'])
    print('  MODE oracle    in-sample [ILLEGAL]   = %.4f' % out['mode_in_sample'])
    print('  CONVEX oracle  in-sample [ILLEGAL]   = %.4f' % out['convex_in_sample'])
    for s in splits:
        print(f'\n--- SPLIT = {s} : HELD-OUT pooled RMSE (full regularization path) ---')
        print('%-10s ' % 'alpha' + ' '.join('%9s' % (f'top{k}' if k else 'full') for k in topks))
        for a in alphas:
            print('%-10g ' % a + ' '.join('%9.4f' % out['heldout'][s][f'a{a:g}'][f'k{k}']
                                          for k in topks))
        print('  MODE oracle held-out (full pool)  = %.4f' % out['mode_heldout'][s])
    print('\n--- md_half FORWARD ONLY (fit first half by MD -> eval second half) ---')
    print('%-10s ' % 'alpha' + ' '.join('%9s' % (f'top{k}' if k else 'full') for k in topks))
    for a in alphas:
        print('%-10g ' % a + ' '.join('%9.4f' % out['heldout_md_forward'][f'a{a:g}'][f'k{k}']
                                      for k in topks))
    print('  MODE oracle forward held-out = %.4f' % out['mode_heldout_md_forward'])

    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print('\nwrote', args.out, flush=True)
    print('total %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_wells', type=int, default=0)
    ap.add_argument('--iters', type=int, default=800)
    ap.add_argument('--block', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=str, default=OUT)
    a = ap.parse_args()
    run(a)
