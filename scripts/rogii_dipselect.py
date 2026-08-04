"""DIP-MATCH SELECTION over the multimodal candidate pool (CHEAP re-scoring).

THE IDEA UNDER TEST
-------------------
`rate_mean = r_hat` under-delivers because the PF DISOBEYS the commanded dip
(median gain 1.001 but mean 0.878 -> heavy left tail).  So stop commanding;
instead SELECT, from the already-generated multimodal pool, the candidate whose
REALISED dip is closest to the independently-estimated r_hat.

DEFINITIONS
-----------
  U            := TVT + Z                       (the PF's own state)
  realised dip := (U[end] - U[ps]) / (MD[end] - MD[ps])   measured on the
                  candidate's OWN projected TVT over the eval rows.  NO TRUTH.
  r_hat        := neighbour marker-surface gradient along the target well's own
                  known (X,Y) path, exclude_radius=500 (leave-one-well-out +
                  500 ft spatial hole).  Read verbatim from dip_full_excl500.json
                  (produced by rogii_dipprior_falsify.py).  NO TRUTH.
  sigma        := 0.0064  (MEASURED err std of r_hat, n=773)

LEAKAGE
-------
Selection uses ONLY: candidate predictions (generated from the well's own heel +
own typewell), score_gr (own lateral GR + own typewell), the leave-one-pad-out
marker surface (OTHER wells only), and r_hat (OTHER wells only, r=500 hole).
The target well's own TVT and its own marker columns are NEVER read for
selection -- marker = TVT + Z + c, i.e. the markers ARE the label.
Truth enters ONLY in `rmse` (precomputed by the generator) AFTER selection.

HARNESS CHECKS (must both pass or the numbers are void)
------------------------------------------------------
  oracle    over the full pool == 4.4936
  incumbent (candidate 0)      == 10.1420
"""
from __future__ import annotations
import os, sys, time, json, argparse
import numpy as np

sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/scripts'))

from tvt.io import load_dataset, data_root
from rogii_rerank import MarkerSurface, _rmse

SIGMA = 0.0064          # measured err std of r_hat (falsifier (a), n=773)
TAIL_THRESH = 15.0
NEG = -1e18


# ---------------------------------------------------------------------------
# per-well: everything a ranker could legally need
# ---------------------------------------------------------------------------
def process_well(wd, rec, surface, r_hat):
    try:
        hw = wd.features.reset_index(drop=True)
        tvt_in = hw['TVT_input'].to_numpy(float)
        ev_idx = np.flatnonzero(~np.isfinite(tvt_in))
        kn_idx = np.flatnonzero(np.isfinite(tvt_in))
        if len(ev_idx) == 0 or len(kn_idx) == 0:
            return dict(wid=rec['wid'], error='no eval/known rows')

        MD = hw['MD'].to_numpy(float); Z = hw['Z'].to_numpy(float)
        X = hw['X'].to_numpy(float);   Y = hw['Y'].to_numpy(float)
        ps = int(kn_idx[-1]); end = int(ev_idx[-1])
        dMD = float(MD[end] - MD[ps])
        last_tvt = float(tvt_in[ps])
        truth = np.asarray(rec['truth'], float)
        pred = np.asarray(rec['pred'], float)          # (n_cand, n_ev)
        if pred.shape[1] != len(ev_idx):
            return dict(wid=rec['wid'], error='ev length mismatch')

        # ---- realised dip of every candidate (NO TRUTH) --------------------
        U_ps = last_tvt + Z[ps]
        realised = (pred[:, -1] + Z[end] - U_ps) / max(dMD, 1.0)

        # ---- true sustained dip (SCORING ONLY) -----------------------------
        r_true = float((truth[-1] + Z[end] - U_ps) / max(dMD, 1.0))

        # ---- leave-one-pad-out surface path (OTHER pads only) --------------
        tvt_surf = None
        if surface is not None:
            pc = surface.pad_codes[surface.pad_of[rec['wid']]]
            top = surface.predict(X[ev_idx], Y[ev_idx], pc)
            ps_top = surface.predict(np.array([X[ps]]), np.array([Y[ps]]), pc)[0]
            if np.isfinite(ps_top) and np.isfinite(top).mean() > 0.5:
                c = last_tvt - (ps_top - Z[ps])   # datum constant from the KNOWN heel
                t = top - Z[ev_idx] + c
                if not np.isfinite(t).all():
                    g = np.isfinite(t)
                    t = np.interp(np.arange(len(t)), np.flatnonzero(g), t[g])
                tvt_surf = t

        if tvt_surf is None:
            s_surf = np.full(len(pred), np.nan)
            surf_rmse = np.nan
        else:
            d = pred - tvt_surf[None, :]
            s_surf = -np.sqrt(np.mean(d * d, axis=1))
            surf_rmse = _rmse(tvt_surf, truth)

        return dict(
            wid=rec['wid'],
            pred=pred, truth=truth,
            tvt_surf=tvt_surf,
            n_ev=int(len(truth)),
            r_hat=float(r_hat) if r_hat is not None else np.nan,
            r_true=r_true,
            dMD=dMD,
            ir=float(rec['ir']),
            surf_rmse=surf_rmse,
            rmse=np.asarray(rec['rmse'], float),
            sse=np.asarray(rec['rmse'], float) ** 2 * len(truth),
            realised=realised,
            hyp_dip=np.asarray(rec['hyp_dip'], float),
            score_gr=np.asarray(rec['score_gr'], float),
            score_pf=np.asarray(rec['score_pf'], float),
            s_surf=s_surf,
            source=np.asarray(rec['source']),
            n_branches_all=int(rec['n_branches_all']),
        )
    except Exception as e:
        import traceback
        return dict(wid=rec['wid'], error=repr(e) + '\n' + traceback.format_exc())


# ---------------------------------------------------------------------------
# rankers: r -> picked candidate index.  All INFERENCE-LEGAL except `oracle`.
# ---------------------------------------------------------------------------
def _argmax(s):
    s = np.where(np.isfinite(s), s, NEG)
    return int(np.argmax(s))


def pick_incumbent(r):
    return 0


def pick_oracle(r):
    return int(np.argmin(r['rmse']))


def pick_dip_realised(r):
    if not np.isfinite(r['r_hat']):
        return 0
    return int(np.argmin(np.abs(r['realised'] - r['r_hat'])))


def pick_dip_hyp(r):
    """Rank by the ORIGINATING (commanded) dip r_h instead of the realised one.
    Candidates with no hypothesis dip (incumbent / baseline branches / beam)
    have hyp_dip = NaN and are excluded; if none survive, fall back to 0."""
    if not np.isfinite(r['r_hat']):
        return 0
    d = np.abs(r['hyp_dip'] - r['r_hat'])
    if not np.isfinite(d).any():
        return 0
    d = np.where(np.isfinite(d), d, np.inf)
    # deterministic tie-break among identical commanded dips: best GR fit
    m = d <= d.min() + 1e-12
    idx = np.flatnonzero(m)
    return int(idx[_argmax(r['score_gr'][idx])])


def pick_surface(r):
    return _argmax(r['s_surf'])


def pick_gr(r):
    return _argmax(r['score_gr'])


def pick_pf(r):
    return _argmax(r['score_pf'])


def _band(r, tol_sigma):
    """Indices whose REALISED dip is within tol_sigma*SIGMA of r_hat.
    Never empty: falls back to the single nearest candidate."""
    d = np.abs(r['realised'] - r['r_hat'])
    m = d <= tol_sigma * SIGMA
    if not m.any():
        return np.array([int(np.argmin(d))])
    return np.flatnonzero(m)


def pick_dip_then_gr(tol):
    def f(r):
        if not np.isfinite(r['r_hat']):
            return 0
        idx = _band(r, tol)
        return int(idx[_argmax(r['score_gr'][idx])])
    return f


def pick_dip_then_surf(tol):
    def f(r):
        if not np.isfinite(r['r_hat']):
            return 0
        idx = _band(r, tol)
        if not np.isfinite(r['s_surf'][idx]).any():
            return int(idx[_argmax(r['score_gr'][idx])])
        return int(idx[_argmax(r['s_surf'][idx])])
    return f


def pick_dip_then_pf(tol):
    def f(r):
        if not np.isfinite(r['r_hat']):
            return 0
        idx = _band(r, tol)
        return int(idx[_argmax(r['score_pf'][idx])])
    return f


def pick_surf_then_dip(tol_ft):
    """E: restrict by SURFACE misfit (within tol_ft of the best), then take the
    candidate nearest r_hat among those."""
    def f(r):
        if not np.isfinite(r['r_hat']) or not np.isfinite(r['s_surf']).any():
            return pick_dip_realised(r)
        s = np.where(np.isfinite(r['s_surf']), r['s_surf'], NEG)
        idx = np.flatnonzero(s >= s.max() - tol_ft)
        return int(idx[np.argmin(np.abs(r['realised'][idx] - r['r_hat']))])
    return f


def pick_dip_gr_blend(lam):
    """E2: soft combination -- maximise score_gr - lam * ((realised-r_hat)/SIGMA)^2.
    lam is a Gaussian prior weight on the dip in units of GR log-lik."""
    def f(r):
        if not np.isfinite(r['r_hat']):
            return pick_gr(r)
        z = (r['realised'] - r['r_hat']) / SIGMA
        return _argmax(r['score_gr'] - lam * z * z)
    return f


# ---------------------------------------------------------------------------
# COMBINERS: return a PREDICTION VECTOR, not an index.
#
# WHY.  Pooled RMSE is an L2 metric, so it is minimised by the posterior MEAN,
# not the posterior MODE.  Every ranker above is an argmax = a mode.  The
# incumbent is NOT: it is a likelihood-weighted AVERAGE over 128 seeds -- which
# is exactly why it survives (10.14) while argmax over the same pool explodes
# (pf_baseline = 59.96).  So the honest comparison for a dip prior is not
# "pick the candidate nearest r_hat" but "AVERAGE the candidates consistent
# with r_hat".  These are still strictly inference-legal.
# ---------------------------------------------------------------------------
def comb_mean_band(tol):
    def f(r):
        if not np.isfinite(r['r_hat']):
            return r['pred'][0]
        return r['pred'][_band(r, tol)].mean(0)
    return f


def comb_softmax_band(tol, temp, key='score_gr'):
    def f(r):
        if not np.isfinite(r['r_hat']):
            return r['pred'][0]
        idx = _band(r, tol)
        s = np.where(np.isfinite(r[key][idx]), r[key][idx], NEG)
        w = np.exp((s - s.max()) / temp)
        w = w / w.sum()
        return (w[:, None] * r['pred'][idx]).sum(0)
    return f


def comb_gauss_dip(tol_sigma):
    """Gaussian weights on the dip mismatch: w ~ exp(-z^2/2) with z in units of
    tol_sigma*SIGMA. A soft version of comb_mean_band."""
    def f(r):
        if not np.isfinite(r['r_hat']):
            return r['pred'][0]
        z = (r['realised'] - r['r_hat']) / (tol_sigma * SIGMA)
        w = np.exp(-0.5 * z * z)
        if not np.isfinite(w).any() or w.sum() <= 0:
            return r['pred'][0]
        w = w / w.sum()
        return (w[:, None] * r['pred']).sum(0)
    return f


def comb_all_mean(r):
    return r['pred'].mean(0)


def comb_surface(r):
    return r['tvt_surf'] if r['tvt_surf'] is not None else r['pred'][0]


def comb_shrink(inner, lam):
    """Shrink a combiner toward the incumbent: lam=0 -> incumbent, 1 -> inner."""
    def f(r):
        return (1 - lam) * r['pred'][0] + lam * np.asarray(inner(r), float)
    return f


def metrics_pred(res, preds):
    sse = np.array([float(np.sum((p - r['truth']) ** 2)) for r, p in zip(res, preds)])
    n = sum(r['n_ev'] for r in res)
    pooled = float(np.sqrt(sse.sum() / n))
    per = np.sqrt(sse / np.array([r['n_ev'] for r in res]))
    tail = np.array([r['rmse'][0] > TAIL_THRESH for r in res])
    tmean = float(per[tail].mean()) if tail.any() else np.nan
    resc = int((per[tail] < TAIL_THRESH).sum())
    return dict(pooled=pooled, tail_mean=tmean, n_gt15=int((per > TAIL_THRESH).sum()),
                rescued=resc, n_tail=int(tail.sum()))


def metrics(res, picks):
    sse = sum(r['sse'][p] for r, p in zip(res, picks))
    n = sum(r['n_ev'] for r in res)
    pooled = float(np.sqrt(sse / n))
    tail = [(r, p) for r, p in zip(res, picks) if r['rmse'][0] > TAIL_THRESH]
    tmean = float(np.mean([r['rmse'][p] for r, p in tail])) if tail else np.nan
    resc = int(sum(1 for r, p in tail if r['rmse'][p] < TAIL_THRESH))
    n15 = int(sum(1 for r, p in zip(res, picks) if r['rmse'][p] > TAIL_THRESH))
    top1 = float(np.mean([r['rmse'][p] <= r['rmse'].min() + 1e-6
                          for r, p in zip(res, picks)]))
    # realised-dip error of the SELECTED candidate vs truth
    de = np.array([r['realised'][p] - r['r_true'] for r, p in zip(res, picks)])
    return dict(pooled=pooled, tail_mean=tmean, n_gt15=n15, rescued=resc,
                n_tail=len(tail), top1=top1,
                dip_err_std=float(np.std(de)), dip_err_mae=float(np.mean(np.abs(de))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', default='~/scratch/rogii/repro/multimodal_candidates.npz')
    ap.add_argument('--dipjson', default='~/scratch/rogii/repro/dip_full_excl500.json')
    ap.add_argument('--jobs', type=int, default=24)
    ap.add_argument('--marker', default='ASTNU')
    ap.add_argument('--n_wells', type=int, default=0)
    ap.add_argument('--out', default='')
    ap.add_argument('--dump', default='')
    args = ap.parse_args()

    p = os.path.expanduser(args.npz)
    print('loading candidates:', p, flush=True)
    t0 = time.time()
    d = np.load(p, allow_pickle=True)
    # NOTE: NpzFile does NOT cache -- `d[key]` re-decompresses the WHOLE member
    # on every access. Reading inside a per-well loop (as rogii_rerank.py does)
    # decompresses the ~4 GB `pred` array once PER WELL. Hoist every read out.
    wids = [str(w) for w in d['wids']]
    A = {k: d[k] for k in ('truth', 'pred', 'rmse', 'score_gr', 'score_pf',
                           'hyp_dip', 'source', 'ir', 'n_branches_all')}
    print('  decompressed members in %.1fs' % (time.time() - t0), flush=True)
    recs = [dict(wid=w, truth=A['truth'][i], pred=A['pred'][i],
                 rmse=A['rmse'][i], score_gr=A['score_gr'][i],
                 score_pf=A['score_pf'][i], hyp_dip=A['hyp_dip'][i],
                 source=A['source'][i], ir=A['ir'][i],
                 n_branches_all=A['n_branches_all'][i])
            for i, w in enumerate(wids)]
    print('  %d wells, loaded in %.1fs' % (len(recs), time.time() - t0), flush=True)

    dj = {r['wid']: r['r_hat'] for r in json.load(open(os.path.expanduser(args.dipjson)))}
    print('  r_hat (exclude_radius=500) for %d wells' % len(dj), flush=True)

    if args.n_wells > 0:
        recs = recs[:args.n_wells]

    t0 = time.time()
    ds = load_dataset(data_root(), 'train')
    print('loaded dataset (%d wells) in %.1fs' % (len(ds), time.time() - t0), flush=True)

    t0 = time.time()
    surface = MarkerSurface(ds, marker=args.marker)
    print('marker surface [%s]: %d bins / %d pads in %.1fs'
          % (args.marker, len(surface.bx), len(set(surface.bp.tolist())),
             time.time() - t0), flush=True)

    from joblib import Parallel, delayed
    t0 = time.time()
    res = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(process_well)(ds[r['wid']], r, surface, dj.get(r['wid']))
        for r in recs)
    for r in res:
        if 'error' in r:
            print('WELL ERROR', r['wid'], r['error'][:200], flush=True)
    res = [r for r in res if 'error' not in r]
    print('scored %d wells in %.1fs' % (len(res), time.time() - t0), flush=True)

    report(res, args.out or None)
    if args.dump:
        dump(res, args.dump)


# ---------------------------------------------------------------------------
def report(res, out_json=None):
    print('\n' + '=' * 78)
    print('RESULTS  wells=%d  eval_rows=%d' % (len(res), sum(r['n_ev'] for r in res)))
    print('=' * 78)

    # ---- HARNESS CHECKS ---------------------------------------------------
    m_inc = metrics(res, [pick_incumbent(r) for r in res])
    m_orc = metrics(res, [pick_oracle(r) for r in res])
    print('\n=== HARNESS CHECKS ===')
    print('  incumbent (candidate 0) pooled = %.4f   (must be 10.1420)  %s'
          % (m_inc['pooled'], 'OK' if abs(m_inc['pooled'] - 10.1420) < 5e-4 else '*** MISMATCH ***'))
    print('  oracle (full pool)      pooled = %.4f   (must be  4.4936)  %s'
          % (m_orc['pooled'], 'OK' if abs(m_orc['pooled'] - 4.4936) < 5e-4 else '*** MISMATCH ***'))
    ok = (abs(m_inc['pooled'] - 10.1420) < 5e-4) and (abs(m_orc['pooled'] - 4.4936) < 5e-4)
    if not ok:
        print('\n  *** HARNESS IS BROKEN -- DO NOT TRUST THE NUMBERS BELOW ***')

    nr = sum(1 for r in res if not np.isfinite(r['r_hat']))
    print('  wells with NO r_hat (fall back to incumbent): %d/%d' % (nr, len(res)))
    ns = sum(1 for r in res if not np.isfinite(r['s_surf']).any())
    print('  wells with NO surface path                  : %d/%d' % (ns, len(res)))

    # ---- r_hat quality re-check (independent of the pool) -----------------
    rh = np.array([r['r_hat'] for r in res]); rt = np.array([r['r_true'] for r in res])
    ir = np.array([r['ir'] for r in res])
    m = np.isfinite(rh)
    print('\n=== r_hat SANITY (should reproduce std 0.0064, corr 0.983) ===')
    print('  r_hat - r_true: mean=%+.5f std=%.5f corr=%.4f  (n=%d)'
          % (np.mean(rh[m] - rt[m]), np.std(rh[m] - rt[m]),
             np.corrcoef(rh[m], rt[m])[0, 1], m.sum()))
    print('  ir    - r_true: mean=%+.5f std=%.5f corr=%.4f'
          % (np.mean(ir - rt), np.std(ir - rt), np.corrcoef(ir, rt)[0, 1]))

    # ---- RANKER TABLE -----------------------------------------------------
    rankers = [
        ('incumbent (B_sel_proj) [control]', pick_incumbent),
        ('pf_baseline (score_pf argmax)', pick_pf),
        ('gr_only (score_gr argmax)', pick_gr),
        ('B  surface_consistency', pick_surface),
        ('A1 dip_match (REALISED dip)', pick_dip_realised),
        ('A2 dip_match (commanded r_h)', pick_dip_hyp),
    ]
    for t in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        rankers.append(('C  dip%.2fs -> score_gr' % t, pick_dip_then_gr(t)))
    for t in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        rankers.append(('D  dip%.2fs -> surface' % t, pick_dip_then_surf(t)))
    for t in (0.5, 1.0, 2.0):
        rankers.append(('E0 dip%.2fs -> score_pf' % t, pick_dip_then_pf(t)))
    for t in (1.0, 3.0, 10.0):
        rankers.append(('E1 surf%.0fft -> dip' % t, pick_surf_then_dip(t)))
    for lam in (1.0, 10.0, 100.0, 1000.0, 10000.0):
        rankers.append(('E2 gr - %.0f*z^2 (soft dip prior)' % lam, pick_dip_gr_blend(lam)))
    rankers.append(('F  ORACLE (illegal, bound)', pick_oracle))

    rows = []
    print('\n=== RANKER COMPARISON (full pool incl. beam; all legal except F) ===')
    print('%-34s %8s %9s %6s %10s %7s %9s' %
          ('ranker', 'pooled', 'tailMean', '>15', 'rescued/72', 'top1%', 'dipErrStd'))
    for name, f in rankers:
        picks = [f(r) for r in res]
        mm = metrics(res, picks)
        rows.append((name, mm))
        print('%-34s %8.4f %9.2f %6d %10s %7.1f %9.5f'
              % (name, mm['pooled'], mm['tail_mean'], mm['n_gt15'],
                 '%d/%d' % (mm['rescued'], mm['n_tail']), 100 * mm['top1'],
                 mm['dip_err_std']))

    # ---- COMBINERS (mean, not mode) --------------------------------------
    print('\n=== COMBINERS: AVERAGE the dip-consistent candidates (all legal) ===')
    print('    RMSE is L2 => minimised by the posterior MEAN, not the MODE.')
    print('    Every ranker above is a MODE. The incumbent is a MEAN -- which is')
    print('    why it beats every argmax over its own pool.')
    combs = [('surface path alone (no pool)', comb_surface),
             ('mean of ALL candidates', comb_all_mean)]
    for t in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        combs.append(('G1 mean|dip within %.2fs' % t, comb_mean_band(t)))
    for t in (0.5, 1.0, 2.0, 4.0):
        combs.append(('G2 gauss dip weights s=%.2fs' % t, comb_gauss_dip(t)))
    for t, tp in ((1.0, 50.0), (1.0, 200.0), (2.0, 50.0), (2.0, 200.0)):
        combs.append(('G3 dip%.1fs, gr-softmax T=%.0f' % (t, tp), comb_softmax_band(t, tp)))
    for t, tp in ((1.0, 2.0), (2.0, 2.0), (2.0, 5.0)):
        combs.append(('G4 dip%.1fs, surf-softmax T=%.0f' % (t, tp),
                      comb_softmax_band(t, tp, key='s_surf')))
    print('%-38s %8s %9s %6s %10s' % ('combiner', 'pooled', 'tailMean', '>15', 'rescued/72'))
    best = None
    for name, f in combs:
        mm = metrics_pred(res, [f(r) for r in res])
        print('%-38s %8.4f %9.2f %6d %10s'
              % (name, mm['pooled'], mm['tail_mean'], mm['n_gt15'],
                 '%d/%d' % (mm['rescued'], mm['n_tail'])))
        if best is None or mm['pooled'] < best[1]:
            best = (f, mm['pooled'], name)

    # shrink the best combiner toward the incumbent
    if best is not None:
        print('\n    SHRINKAGE of the best combiner (%s) toward the incumbent:' % best[2])
        print('    %-10s %8s' % ('lambda', 'pooled'))
        for lam in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0):
            mm = metrics_pred(res, [comb_shrink(best[0], lam)(r) for r in res])
            print('    %-10.2f %8.4f' % (lam, mm['pooled']))

    # ---- THE GAP DECOMPOSITION -------------------------------------------
    print('\n' + '=' * 78)
    print('GAP DECOMPOSITION: is the oracle-best candidate the one nearest r_hat?')
    print('=' * 78)
    orc = [pick_oracle(r) for r in res]
    dm = [pick_dip_realised(r) for r in res]

    # (i) realised-dip error of the ORACLE-BEST candidate
    orc_dip_err_true = np.array([r['realised'][p] - r['r_true'] for r, p in zip(res, orc)])
    orc_dip_dist_rhat = np.array([abs(r['realised'][p] - r['r_hat']) for r, p in zip(res, orc)])
    rhat_err = np.array([r['r_hat'] - r['r_true'] for r, p in zip(res, orc)])
    print('\n(i) ORACLE-BEST candidate, realised dip:')
    print('    |realised(oracle) - r_true| : median=%.5f  mean=%.5f'
          % (np.nanmedian(np.abs(orc_dip_err_true)), np.nanmean(np.abs(orc_dip_err_true))))
    print('    |realised(oracle) - r_hat|  : median=%.5f  mean=%.5f   (= %.2f sigma median)'
          % (np.nanmedian(orc_dip_dist_rhat), np.nanmean(orc_dip_dist_rhat),
             np.nanmedian(orc_dip_dist_rhat) / SIGMA))
    print('    |r_hat - r_true|            : median=%.5f  mean=%.5f'
          % (np.nanmedian(np.abs(rhat_err)), np.nanmean(np.abs(rhat_err))))
    print('    => the oracle-best candidate realises the TRUE dip to within'
          ' %.5f (median); r_hat itself is off by %.5f (median).'
          % (np.nanmedian(np.abs(orc_dip_err_true)), np.nanmedian(np.abs(rhat_err))))

    # (ii) rank of the oracle-best under the dip_match ordering
    ranks = []
    for r, p in zip(res, orc):
        if not np.isfinite(r['r_hat']):
            continue
        d = np.abs(r['realised'] - r['r_hat'])
        ranks.append(int(np.sum(d < d[p])))
    ranks = np.array(ranks)
    ncand = np.array([len(r['rmse']) for r in res])
    print('\n(ii) RANK of the oracle-best candidate under |realised - r_hat| ASC'
          ' (0 = dip_match would pick it):')
    for k in (1, 2, 3, 5, 10, 20):
        print('     within top-%-3d : %3d/%3d (%5.1f%%)'
              % (k, int((ranks < k).sum()), len(ranks), 100 * (ranks < k).mean()))
    print('     median rank = %.0f   mean rank = %.1f   (median pool size = %.0f)'
          % (np.median(ranks), ranks.mean(), np.median(ncand)))

    # (iii) the SECOND AXIS: spread of RMSE among same-dip candidates
    print('\n(iii) SECOND AXIS: among candidates whose REALISED dip is within'
          ' 1 sigma of the\n      oracle-best candidate\'s realised dip, how much'
          ' does true RMSE vary?')
    spans, bests, worsts, nin = [], [], [], []
    gr_pick_in_band, surf_pick_in_band = [], []
    for r, p in zip(res, orc):
        d = np.abs(r['realised'] - r['realised'][p])
        m = d <= SIGMA
        if m.sum() < 2:
            continue
        rm = r['rmse'][m]
        spans.append(float(rm.max() - rm.min()))
        bests.append(float(rm.min())); worsts.append(float(rm.max()))
        nin.append(int(m.sum()))
        idx = np.flatnonzero(m)
        gr_pick_in_band.append(float(r['rmse'][idx[_argmax(r['score_gr'][idx])]]))
        if np.isfinite(r['s_surf'][idx]).any():
            surf_pick_in_band.append(float(r['rmse'][idx[_argmax(r['s_surf'][idx])]]))
    spans = np.array(spans)
    print('      wells with >=2 same-dip candidates: %d/%d  (median band size %.0f)'
          % (len(spans), len(res), np.median(nin)))
    print('      RMSE span within the same-dip band: median=%.2f mean=%.2f p90=%.2f ft'
          % (np.median(spans), spans.mean(), np.percentile(spans, 90)))
    print('      best-in-band RMSE  median=%.2f | worst-in-band RMSE median=%.2f'
          % (np.median(bests), np.median(worsts)))
    print('      RMSE the GR score picks WITHIN the band: median=%.2f  mean=%.2f'
          % (np.median(gr_pick_in_band), np.mean(gr_pick_in_band)))
    if surf_pick_in_band:
        print('      RMSE the SURFACE score picks WITHIN the band: median=%.2f  mean=%.2f'
              % (np.median(surf_pick_in_band), np.mean(surf_pick_in_band)))

    # (iv) an ORACLE-r_hat control: what if r_hat were PERFECT?
    print('\n(iv) CONTROL -- if r_hat were PERFECT (r_hat := r_true; ILLEGAL,'
          ' upper bound on\n     how much better a dip estimator could make'
          ' dip_match):')
    for name, f in (('dip_match(r_true)', lambda r: int(np.argmin(np.abs(r['realised'] - r['r_true'])))),
                    ('dip1s(r_true)->gr', None)):
        if f is None:
            def f(r):
                d = np.abs(r['realised'] - r['r_true'])
                m = d <= SIGMA
                idx = np.flatnonzero(m) if m.any() else np.array([int(np.argmin(d))])
                return int(idx[_argmax(r['score_gr'][idx])])
        mm = metrics(res, [f(r) for r in res])
        print('     %-22s pooled=%.4f  tailMean=%.2f  top1=%.1f%%'
              % (name, mm['pooled'], mm['tail_mean'], 100 * mm['top1']))

    # (v) decomposition of dip_match's loss
    print('\n(v) WHERE dip_match LOSES (per-well SSE excess over oracle, pooled):')
    e_dm = np.array([r['sse'][p] for r, p in zip(res, dm)])
    e_or = np.array([r['sse'][p] for r, p in zip(res, orc)])
    exc = e_dm - e_or
    tot = exc.sum()
    o = np.argsort(-exc)
    for frac in (0.05, 0.10, 0.25, 0.50):
        k = int(frac * len(res))
        print('     worst %3d wells (%2.0f%%) carry %5.1f%% of the excess SSE'
              % (k, 100 * frac, 100 * exc[o[:k]].sum() / tot))
    print('     pooled if the worst 5%% of wells were oracle-picked: %.4f'
          % float(np.sqrt((e_dm.sum() - exc[o[:int(0.05 * len(res))]].sum())
                          / sum(r['n_ev'] for r in res))))

    print('\n(vi) WORST 20 WELLS for dip_match (base=incumbent, orc=oracle,'
          ' dm=dip_match):')
    print('%-10s %7s %7s %7s %9s %9s %9s %7s' %
          ('well', 'base', 'orc', 'dm', 'r_true', 'r_hat', 'real(dm)', 'nCand'))
    for i in o[:20]:
        r = res[i]
        print('%-10s %7.1f %7.1f %7.1f %+9.4f %+9.4f %+9.4f %7d'
              % (r['wid'], r['rmse'][0], r['rmse'][orc[i]], r['rmse'][dm[i]],
                 r['r_true'], r['r_hat'], r['realised'][dm[i]], len(r['rmse'])))

    # ---- (vii) IS THE SECOND AXIS REAL? ----------------------------------
    # Control the endpoint dip PERFECTLY (using truth -- illegal, diagnostic
    # only) and ask what RMSE remains. If a near-perfect endpoint dip still
    # leaves a large RMSE spread, the residual is PATH SHAPE, not dip.
    print('\n' + '=' * 78)
    print('(vii) IS DIP SUFFICIENT?  Control the endpoint dip with TRUTH.')
    print('=' * 78)
    for tolr in (0.1, 0.25, 0.5, 1.0):
        best_in, pick_in, nin, ep = [], [], [], []
        for r in res:
            d = np.abs(r['realised'] - r['r_true'])
            m = d <= tolr * SIGMA
            if not m.any():
                continue
            idx = np.flatnonzero(m)
            rm = r['rmse'][idx]
            best_in.append(float(rm.min()))
            pick_in.append(float(rm[_argmax(r['score_gr'][idx])]))
            nin.append(len(idx))
            ep.append(float(np.median(d[idx])) * r['dMD'])
        print('  |realised - r_true| <= %.2f sigma  (endpoint TVT err <= %.1f ft):'
              % (tolr, tolr * SIGMA * np.median([r['dMD'] for r in res])))
        print('     wells with a candidate in band: %3d/%3d   median band size %.0f'
              % (len(best_in), len(res), np.median(nin)))
        print('     BEST-in-band RMSE   : median=%6.2f  mean=%6.2f'
              % (np.median(best_in), np.mean(best_in)))
        print('     GR-picked-in-band   : median=%6.2f  mean=%6.2f'
              % (np.median(pick_in), np.mean(pick_in)))
        print('     => endpoint is pinned to ~%.1f ft, yet RMSE spans this much'
              ' => the residual is PATH SHAPE.' % np.median(ep))

    # ---- (viii) DIP-ESTIMATOR SENSITIVITY CURVE --------------------------
    # How accurate would a dip estimator have to be for dip_match to win?
    # Feed dip_match r_true corrupted by Gaussian noise of known sigma.
    print('\n' + '=' * 78)
    print('(viii) DIP-ESTIMATOR SENSITIVITY: dip_match given r_true + N(0,s).')
    print('       (r_hat today has s = 0.0064.  s = 0 is a PERFECT estimator.)')
    print('=' * 78)
    print('  %-12s %10s %10s %10s' % ('s(dip)', 'select', 'mean|1s band', 'endpt ft'))
    rng = np.random.default_rng(0)
    for s in (0.0, 0.0005, 0.001, 0.002, 0.004, 0.0064, 0.010):
        noise = rng.normal(0, s, len(res)) if s > 0 else np.zeros(len(res))
        picks, prds = [], []
        for r, nz in zip(res, noise):
            tgt = r['r_true'] + nz
            d = np.abs(r['realised'] - tgt)
            picks.append(int(np.argmin(d)))
            m = d <= SIGMA
            prds.append(r['pred'][m].mean(0) if m.any()
                        else r['pred'][int(np.argmin(d))])
        m1 = metrics(res, picks)
        m2 = metrics_pred(res, prds)
        print('  %-12.4f %10.4f %10.4f %10.1f'
              % (s, m1['pooled'], m2['pooled'],
                 s * np.median([r['dMD'] for r in res])))
    print('  NOTE: `select` = argmin|realised - target| (a MODE);'
          ' `mean|1s band` = average\n        of candidates within 1 sigma (a MEAN).'
          ' Both use TRUTH -> illegal; this is a\n        SENSITIVITY CURVE, not a'
          ' proposed method.')

    # ---- (ix) HOW MUCH LEGAL SIGNAL IS IN THE BAND? ----------------------
    print('\n' + '=' * 78)
    print('(ix) LEGAL SIGNAL WITHIN the r_hat 1-sigma band: Spearman corr of true')
    print('     RMSE vs each legal score. rho ~ 0 => the score is UNINFORMATIVE.')
    print('=' * 78)

    def _sp(a, b):
        if len(a) < 3:
            return np.nan
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        if ra.std() == 0 or rb.std() == 0:
            return np.nan
        return float(np.corrcoef(ra, rb)[0, 1])

    cg, cs, cd = [], [], []
    for r in res:
        if not np.isfinite(r['r_hat']):
            continue
        idx = _band(r, 1.0)
        if len(idx) < 3:
            continue
        rm = r['rmse'][idx]
        cg.append(_sp(rm, r['score_gr'][idx]))
        if np.isfinite(r['s_surf'][idx]).all():
            cs.append(_sp(rm, r['s_surf'][idx]))
        cd.append(_sp(rm, np.abs(r['realised'][idx] - r['r_hat'])))
    for nm, c, good in (('corr(RMSE, score_gr)', cg, 'useful if rho<0'),
                        ('corr(RMSE, s_surf)', cs, 'useful if rho<0'),
                        ('corr(RMSE, |realised-r_hat|)', cd, 'useful if rho>0')):
        c = np.array([v for v in c if np.isfinite(v)])
        print('  %-30s mean rho=%+.3f  median=%+.3f   [%s]  (n=%d)'
              % (nm, c.mean(), np.median(c), good, len(c)))

    if out_json:
        json.dump({n: {k: (None if not np.isfinite(v) else v) for k, v in m.items()}
                   for n, m in rows}, open(os.path.expanduser(out_json), 'w'), indent=1)
        print('\nwrote', out_json)


def dump(res, path):
    path = os.path.expanduser(path)
    np.savez_compressed(
        path,
        wids=np.array([r['wid'] for r in res]),
        r_hat=np.array([r['r_hat'] for r in res]),
        r_true=np.array([r['r_true'] for r in res]),
        ir=np.array([r['ir'] for r in res]),
        n_ev=np.array([r['n_ev'] for r in res]),
        surf_rmse=np.array([r['surf_rmse'] for r in res]),
        rmse=np.array([r['rmse'] for r in res], dtype=object),
        realised=np.array([r['realised'] for r in res], dtype=object),
        hyp_dip=np.array([r['hyp_dip'] for r in res], dtype=object),
        score_gr=np.array([r['score_gr'] for r in res], dtype=object),
        score_pf=np.array([r['score_pf'] for r in res], dtype=object),
        s_surf=np.array([r['s_surf'] for r in res], dtype=object),
        source=np.array([r['source'] for r in res], dtype=object),
    )
    print('dumped per-candidate diagnostics to', path)


if __name__ == '__main__':
    main()
