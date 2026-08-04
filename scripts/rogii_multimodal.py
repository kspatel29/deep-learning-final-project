"""MULTI-MODAL PROPOSAL GENERATOR + oracle diagnostic for the ROGII PF.

THE QUESTION
------------
The top-k oracle proved the PF's candidate pool does not CONTAIN the answer
(perfect ranking of the existing pool caps at 6.88 pooled).  So the PROPOSAL
DISTRIBUTION is the bottleneck.  This script enlarges the proposal distribution
and re-measures the oracle.  The deliverable is a NUMBER: the oracle pooled RMSE
over the enlarged pool.

WHAT AXIS IS ACTUALLY AMBIGUOUS?  (measured; see module-level evidence below)
----------------------------------------------------------------------------
The brief proposed seeding hypotheses at NCC peaks of lateral-GR vs typewell-GR,
i.e. hypothesising a different TVT ANCHOR at the PS.  The data REFUTES that as
the primary axis:

  * truth(first eval row) - last_known_TVT == 0.0 ft for ALL 8 named tail wells
    (measured).  TVT is continuous in MD and TVT at the PS is OBSERVED (it IS
    the last TVT_input).  The initial condition is not ambiguous -- the PF
    already has it exactly right.  A hypothesis starting at last_tvt + delta
    starts WRONG by exactly delta.
  * The error is pure DRIFT.  truth - anchor over the suffix, 5f4d2a52:
    0 -> 11.5 -> 56.0 -> 82.0 -> 51.6 ft.  Non-monotonic and accumulating.
  * The best POSSIBLE constant-offset candidate (RMSE = std(truth - anchor)) is
    31.9 / 16.6 / 6.7 / 14.1 / 9.5 / 11.0 / 14.2 / 20.2 ft on the 8 named wells.
    The entire constant-offset FAMILY is therefore capped far above 4.86 by
    construction, regardless of how many offsets we enumerate.

THE REAL DEFECT (verified by reading the PF and measuring all 773 wells)
-----------------------------------------------------------------------
The PF state is U = TVT + Z; its rate is dU/dMD = apparent structural dip.
The rate dynamics are   rate <- MOM*rate + VN*randn   with MOM=0.998, VN=0.002.
That is an AR(1) MEAN-REVERTING TO ZERO, time constant 1/(1-MOM) = 500 steps,
stationary std = VN/sqrt(1-MOM^2) = 0.0316.

But the TRUE suffix dip is a SUSTAINED value (median 0.0245 over 773 wells).
So over a multi-thousand-station suffix the PF's rate PRIOR actively drags the
dip back toward zero, and resampling collapses what little rate diversity the
0.01-std initial jitter provided.  Meanwhile the heel dip estimate `ir` (median
over the last 30 heel stations) is an unbiased but NOISY estimate of suffix dip:

    true_dip - ir :  mean=0.0003, std=0.0160, p99(|.|)=0.0485   (773 wells)

A dip error of 0.016 sustained over a ~4500 ft suffix is ~72 ft of TVT error --
exactly the magnitude of the observed tail.

=> The ambiguity axis is the SUSTAINED DIP, not the anchor.  The primary
hypothesis family here is therefore a GRID OVER SUSTAINED DIP r_h.  Each r_h is
run as a SEPARATE particle filter that starts at the KNOWN anchor and whose rate
process mean-reverts to r_h instead of 0.  Every hypothesis thus respects the
observed TVT(PS) and is a physically admissible continuous trajectory.

The NCC-offset family from the brief is ALSO generated (family 'off') so that its
contribution is MEASURED rather than asserted.  It is reported separately.

POOL COMPOSITION (per well) -- a strict SUPERSET of the existing topk pool
-------------------------------------------------------------------------
  rank 0 : the INCUMBENT, bit-for-bit B_sel_proj (128 baseline seeds).
  then   : baseline PF branches (== the existing pool), by posterior mass desc.
  then   : hypothesis candidates (families 'dip' and 'off'), by mass desc.
  then   : the 14 standalone beam configs.
Indices 0..n_base_cands-1 reproduce the OLD PF pool verbatim, so oracle@ALL here
MUST be <= the current 6.88.  If it is not, the harness is broken and this script
says so loudly rather than reporting a number.

SEPARATE FILTER PER HYPOTHESIS
------------------------------
Each hypothesis gets its own independent particle population.  Hypotheses are
never pooled into one population (that is exactly what destroys multi-modality --
the surviving mode eats the others at the first resample).

LEAKAGE
-------
Hypotheses are generated ONLY from the well's own heel (TVT_input, Z, MD, GR) and
its own typewell.  The marker columns are NEVER touched (verified identity:
marker = TVT + Z + c, i.e. the markers ARE the label).  Ground truth enters ONLY
in the per-candidate `rmse` AFTER generation -- that is what makes it an oracle.

Usage:
  python -u rogii_multimodal.py --n_wells 20 --jobs 20 \
      --wells 5f4d2a52,81bf5923,4caa7289,ab112491,bb682ebd,11d0f5ac,8612b37f,d924e971
  python -u rogii_multimodal.py --n_wells 0 --jobs 24 \
      --save ~/scratch/rogii/repro/multimodal_candidates.npz
"""
from __future__ import annotations
import os, sys, time, argparse
import numpy as np

sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R

KS = (1, 2, 3, 5, 10)
TAIL_THRESH = 15.0
NAMED_TAIL = ['5f4d2a52', '81bf5923', '4caa7289', 'ab112491',
              'bb682ebd', '11d0f5ac', '8612b37f', 'd924e971']
NAMED_BASE = {'5f4d2a52': 45.2, '81bf5923': 31.5, '4caa7289': 30.5, 'ab112491': 29.5,
              'bb682ebd': 28.4, '11d0f5ac': 27.4, '8612b37f': 26.9, 'd924e971': 24.6}


# ---------------------------------------------------------------------------
# helpers (identical semantics to rogii_topk_oracle.py)
# ---------------------------------------------------------------------------
def _tw_arrays(tw):
    s = tw.sort_values('TVT')
    return (s['TVT'].to_numpy(float), s['GR'].fillna(s['GR'].mean()).to_numpy(float))


def _gr_sigma(hw, tw_tvt, tw_gr):
    kn = hw[hw['TVT_input'].notna()]
    tw_at_k = np.interp(kn['TVT_input'].to_numpy(float), tw_tvt, tw_gr)
    return float(np.clip(np.nanstd(kn['GR'].fillna(0).to_numpy(float) - tw_at_k), 10., 60.))


def _path_gr_loglik(tvt_ev, gr_ev, tw_tvt, tw_gr, gs):
    eg = np.interp(tvt_ev, tw_tvt, tw_gr)
    d = (gr_ev - eg) / gs
    return float(-0.5 * np.minimum(d * d, 600.).sum())


def _logsumexp(a):
    a = np.asarray(a, float)
    m = a.max()
    return float(m + np.log(np.exp(a - m).sum()))


def _cluster_1d(vals, gap):
    order = np.argsort(vals)
    lab = np.empty(len(vals), dtype=int)
    cur = 0
    lab[order[0]] = 0
    for i in range(1, len(order)):
        if vals[order[i]] - vals[order[i - 1]] > gap:
            cur += 1
        lab[order[i]] = cur
    return lab


def _rmse(a, b):
    e = np.asarray(a, float) - np.asarray(b, float)
    return float(np.sqrt(np.mean(e * e)))


def _heel_dip(hw):
    """Reproduce the PF's own `ir`: median dU/dMD over the last 30 heel stations."""
    kn = hw[hw['TVT_input'].notna()]
    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].to_numpy(float))
    dz = np.diff(tail['Z'].to_numpy(float))
    dm = np.diff(tail['MD'].to_numpy(float))
    m = dm > 0
    return float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0


# ---------------------------------------------------------------------------
# hypothesis family 'off': the brief's NCC-peak anchor offsets
# ---------------------------------------------------------------------------
def ncc_offset_hypotheses(hw, ev_idx, tw_tvt, tw_gr, ir, n_off, step=1.0):
    """Cross-correlate the lateral GR against the typewell GR(TVT) over the FULL
    TVT range; return the top `n_off` LOCAL MAXIMA as anchor-offset hypotheses.

    Inference-legal: uses only the heel, the lateral GR, and the own typewell.
    The base path is the ir-projected trajectory (U grows at the heel dip), which
    is a strictly better null than a flat hold.  Score is Pearson correlation, so
    it is shape-only and invariant to GR level/scale.
    """
    if n_off <= 0:
        return []
    kn = hw[hw['TVT_input'].notna()]
    last = kn.iloc[-1]
    U0 = float(last['TVT_input']) + float(last['Z'])
    md0 = float(last['MD'])
    Z = hw['Z'].to_numpy(float)[ev_idx]
    md = hw['MD'].to_numpy(float)[ev_idx]
    base = (U0 + ir * (md - md0)) - Z
    gr = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).to_numpy(float)[ev_idx]
    g = gr - gr.mean()
    gn = float(np.sqrt((g * g).sum())) + 1e-9

    lo = float(tw_tvt[0] - base.max())
    hi = float(tw_tvt[-1] - base.min())
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return []
    deltas = np.arange(lo, hi + step, step)
    if len(deltas) > 3000:
        deltas = np.linspace(lo, hi, 3000)
    sc = np.empty(len(deltas))
    for i, d in enumerate(deltas):
        e = np.interp(base + d, tw_tvt, tw_gr)
        e = e - e.mean()
        sc[i] = float((g * e).sum() / (gn * (float(np.sqrt((e * e).sum())) + 1e-9)))
    loc = [i for i in range(1, len(sc) - 1) if sc[i] >= sc[i - 1] and sc[i] > sc[i + 1]]
    loc.sort(key=lambda i: -sc[i])
    out = []
    for i in loc:
        if len(out) >= n_off:
            break
        d = float(deltas[i])
        if any(abs(d - o[0]) < 5.0 for o in out):
            continue
        out.append((d, float(sc[i])))
    return out


# ---------------------------------------------------------------------------
# per-well generation
# ---------------------------------------------------------------------------
def process_well(wd, n_seeds, n_particles, dedupe_ft, seeds_per_hyp,
                 n_dip, dip_span, n_off, with_beam=True, verbose=True):
    t_w0 = time.time()
    hw = wd.features.copy().reset_index(drop=True)
    tw = wd.typewell.copy()
    tvt_in = hw['TVT_input'].to_numpy(float)
    ev_idx = np.flatnonzero(~np.isfinite(tvt_in))
    if len(ev_idx) == 0 or wd.tvt_true is None:
        return None
    kn = hw[hw['TVT_input'].notna()]
    if len(kn) < 10:
        return None
    last_tvt = float(kn['TVT_input'].iloc[-1])
    truth = np.asarray(wd.tvt_true, float)[ev_idx]

    try:
        pred_arr, liks = R.run_pf_seeds(hw, tw, n_particles=n_particles, n_seeds=n_seeds)
        pf_by_scale = R.blend_pf_seeds(pred_arr, liks)
        tvt_beam = R.run_beam_ensemble(hw, tw)
    except Exception as e:
        print('  [%s] FAILED baseline: %r' % (wd.well_id, e), flush=True)
        return None

    _, variant, _, _ = R.selector_well_code(hw)
    scale, beam_w, hold_w = R.parse_selector_variant(variant)
    tw_tvt, tw_gr = _tw_arrays(tw)
    gs = _gr_sigma(hw, tw_tvt, tw_gr)
    gr_ev = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).to_numpy(float)[ev_idx]
    ir = _heel_dip(hw)

    def finish(base_full):
        """Production selector-variant blend + structural projection -> eval rows."""
        pred = (1.0 - beam_w) * np.asarray(base_full, float) + beam_w * np.asarray(tvt_beam, float)
        pred = (1.0 - hold_w) * pred + hold_w * last_tvt
        return np.asarray(R.apply_projection(hw, ev_idx, pred[ev_idx]), float)

    def mk(pred, lm, source, mean_tvt, hyp_dip, hyp_off):
        return dict(pred=pred,
                    score_pf=_logsumexp(lm) - float(np.log(len(lm))),
                    score_pf_raw=_logsumexp(lm),
                    n_members=int(len(lm)), source=source, mean_tvt=float(mean_tvt),
                    hyp_dip=float(hyp_dip), hyp_off=float(hyp_off),
                    score_gr=_path_gr_loglik(pred, gr_ev, tw_tvt, tw_gr, gs))

    def branches_from(arr, lk, source, hyp_dip, hyp_off):
        sm = arr[:, ev_idx].mean(1)
        lab = _cluster_1d(sm, dedupe_ft)
        out = []
        for c in range(lab.max() + 1):
            m = lab == c
            lm = lk[m]
            wts = np.exp((lm - lm.max()) / float(scale))
            wts = wts / wts.sum()
            p = finish((wts[:, None] * arr[m]).sum(0))
            out.append(mk(p, lm, source, sm[m].mean(), hyp_dip, hyp_off))
        return out, sm

    cands = []

    # ---- rank 0: INCUMBENT (bit-for-bit the production B_sel_proj) ---------
    incumbent = np.asarray(R.apply_projection(
        hw, ev_idx,
        R.apply_selector_variant(variant, pf_by_scale, tvt_beam, last_tvt, hw=hw, tw=tw)[ev_idx]), float)
    cands.append(mk(incumbent, liks, 'incumbent', float(np.mean(pred_arr[:, ev_idx])), np.nan, np.nan))

    # ---- baseline PF branches: the EXISTING pool, verbatim ------------------
    base_br, seed_mean_base = branches_from(pred_arr, liks, 'pf_branch', np.nan, np.nan)
    base_br.sort(key=lambda d: -d['score_pf'])
    n_base_branches = len(base_br)
    cands.extend(base_br)
    n_base_cands = len(cands)          # == old PF pool size

    # ---- NEW: hypothesis families -----------------------------------------
    hyps = []      # (tag, init_tvt, rate_mean, dip, off)
    if n_dip > 0:
        for d in ir + np.linspace(-dip_span, dip_span, n_dip):
            hyps.append(('dip', None, float(d), float(d), 0.0))
    for (dl, _s) in ncc_offset_hypotheses(hw, ev_idx, tw_tvt, tw_gr, ir, n_off):
        hyps.append(('off', last_tvt + dl, ir, ir, dl))

    hyp_cands = []
    all_seed_means = [seed_mean_base]
    for hi, (tag, itvt, rmean, dip, off) in enumerate(hyps):
        try:
            ps, ls = [], []
            for s in range(seeds_per_hyp):
                p, ll = R.run_particle_filter(hw, tw, n_particles=n_particles,
                                              seed=1000 * (hi + 1) + s,
                                              init_tvt=itvt, init_rate=rmean,
                                              rate_mean=rmean)
                ps.append(p)
                ls.append(ll)
            arr = np.stack(ps, 0)
            lk = np.array(ls)
        except Exception as e:
            print('  [%s] hyp %d (%s) failed: %r' % (wd.well_id, hi, tag, e), flush=True)
            continue
        br, sm = branches_from(arr, lk, 'hyp_%s%d' % (tag, hi), dip, off)
        hyp_cands.extend(br)
        all_seed_means.append(sm)
    hyp_cands.sort(key=lambda d: -d['score_pf'])
    cands.extend(hyp_cands)
    n_pf_cands = len(cands)

    # ---- beam pool (reported separately) -----------------------------------
    if with_beam:
        gr_all = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).to_numpy(float)
        hgr = gr_all[ev_idx]
        for i, (bs, mc, es, r) in enumerate(R.BEAM_CONFIGS):
            bpath = R.beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs, mc, es, r)
            full = tvt_in.copy()
            full[ev_idx] = bpath
            pred = (1.0 - hold_w) * full + hold_w * last_tvt
            p = np.asarray(R.apply_projection(hw, ev_idx, pred[ev_idx]), float)
            c = mk(p, np.array([0.0]), 'beam%d' % i, float(np.mean(bpath)), np.nan, np.nan)
            c['score_pf'] = np.nan
            c['score_pf_raw'] = np.nan
            cands.append(c)

    # ---- ORACLE SCORING: ground truth enters ONLY here ---------------------
    for c in cands:
        c['rmse'] = _rmse(c['pred'], truth)

    sm_all = np.concatenate(all_seed_means)
    n_branches_all = int(_cluster_1d(sm_all, dedupe_ft).max() + 1)
    dt = time.time() - t_w0

    orc_old = min(c['rmse'] for c in cands[:n_base_cands])
    orc_new = min(c['rmse'] for c in cands)
    if verbose:
        print('  [%-8s] nev=%5d cnd=%3d hyp=%2d br(base=%d all=%d) ir=%+.4f | '
              'base=%6.2f orcOLD=%6.2f orcNEW=%6.2f | %5.1fs'
              % (wd.well_id, len(ev_idx), len(cands), len(hyps), n_base_branches,
                 n_branches_all, ir, cands[0]['rmse'], orc_old, orc_new, dt), flush=True)

    return dict(
        wid=wd.well_id, truth=truth.astype(np.float32),
        n_pf_cands=n_pf_cands, n_branches=n_base_branches,
        n_branches_all=n_branches_all, n_base_cands=n_base_cands,
        n_hyps=len(hyps), variant=variant, ir=ir, secs=dt,
        pred=np.stack([c['pred'] for c in cands]).astype(np.float32),
        score_pf=np.array([c['score_pf'] for c in cands], float),
        score_pf_raw=np.array([c['score_pf_raw'] for c in cands], float),
        score_gr=np.array([c['score_gr'] for c in cands], float),
        rmse=np.array([c['rmse'] for c in cands], float),
        n_members=np.array([c['n_members'] for c in cands], int),
        mean_tvt=np.array([c['mean_tvt'] for c in cands], float),
        hyp_dip=np.array([c['hyp_dip'] for c in cands], float),
        hyp_off=np.array([c['hyp_off'] for c in cands], float),
        source=np.array([c['source'] for c in cands]),
    )


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def _pooled(results, pick):
    """pick(r) -> index array of allowed candidates. Pooled oracle RMSE."""
    sse = 0.0
    n = 0
    for r in results:
        t = r['truth'].astype(float)
        idx = pick(r)
        best = min(float(np.sum((r['pred'][i].astype(float) - t) ** 2)) for i in idx)
        sse += best
        n += t.size
    return float(np.sqrt(sse / n))


def _mask_by_source(r, pred_fn):
    idx = [i for i, s in enumerate(r['source']) if pred_fn(str(s))]
    return idx if idx else [0]


def report(results, base_rmse_map=None, n_seeds=128):
    n_ev = sum(r['truth'].size for r in results)
    print('\n' + '=' * 78)
    print('RESULTS  wells=%d  eval_rows=%d' % (len(results), n_ev))
    print('=' * 78)

    # ---- headline ----------------------------------------------------------
    inc = _pooled(results, lambda r: [0])
    old_pf = _pooled(results, lambda r: range(r['n_base_cands']))
    old_all = _pooled(results, lambda r: list(range(r['n_base_cands']))
                      + _mask_by_source(r, lambda s: s.startswith('beam')))
    new_pf = _pooled(results, lambda r: range(r['n_pf_cands']))
    new_all = _pooled(results, lambda r: range(len(r['rmse'])))
    dip_only = _pooled(results, lambda r: [0] + _mask_by_source(r, lambda s: s.startswith('hyp_dip')))
    off_only = _pooled(results, lambda r: [0] + _mask_by_source(r, lambda s: s.startswith('hyp_off')))

    print('\n--- HEADLINE: ORACLE POOLED RMSE ---')
    print('  incumbent (B_sel_proj, no oracle)          = %8.4f' % inc)
    print('  OLD pool: incumbent + baseline PF branches = %8.4f   (reference 8.06)' % old_pf)
    print('  OLD pool + 14 beam                         = %8.4f   (reference 6.88)' % old_all)
    print('  NEW pool: OLD PF + hypotheses              = %8.4f' % new_pf)
    print('  NEW pool + 14 beam  <<< HEADLINE           = %8.4f' % new_all)
    print('\n--- ORACLE CONTRIBUTION BY HYPOTHESIS FAMILY (incumbent + that family only) ---')
    print('  incumbent + dip-grid family only           = %8.4f' % dip_only)
    print('  incumbent + NCC-offset family only         = %8.4f' % off_only)

    # ---- SANITY: superset check -------------------------------------------
    print('\n--- SANITY CHECK: enlarged pool is a strict SUPERSET of the old pool ---')
    bad = [r['wid'] for r in results
           if float(np.min(r['rmse'])) > float(np.min(r['rmse'][:r['n_base_cands']])) + 1e-9]
    if new_all > old_all + 1e-9 or bad:
        print('  *** HARNESS BROKEN: enlarged-pool oracle (%.4f) EXCEEDS old-pool oracle'
              ' (%.4f), or %d wells regressed. DO NOT TRUST THESE NUMBERS. ***'
              % (new_all, old_all, len(bad)))
    else:
        print('  OK: per-well oracle never regresses; %.4f <= %.4f.' % (new_all, old_all))

    # ---- branch diversity --------------------------------------------------
    nb0 = np.array([r['n_branches'] for r in results])
    nb1 = np.array([r['n_branches_all'] for r in results])
    print('\n--- DISTINCT BRANCHES PER WELL (dedupe by mean TVT over eval rows) ---')
    for name, nb in (('BASELINE 128 seeds (old)', nb0), ('ENLARGED all seeds (new)', nb1)):
        vals, cnts = np.unique(nb, return_counts=True)
        print('  %-26s min=%d median=%.1f mean=%.2f max=%d' %
              (name, nb.min(), np.median(nb), nb.mean(), nb.max()))
        print('  %-26s histogram -> %s' % ('', ', '.join('%d:%d' % (v, c) for v, c in zip(vals, cnts))))
    print('  (full-773 reference for the OLD histogram: 1:463, 2:166, 3:79, 4:41, 5:18, 6:4, 7:2)')
    print('  single-branch wells: old=%d/%d  new=%d/%d' %
          (int((nb0 == 1).sum()), len(nb0), int((nb1 == 1).sum()), len(nb1)))

    # ---- tail --------------------------------------------------------------
    tail = [r for r in results if r['rmse'][0] > TAIL_THRESH]
    print('\n--- TAIL WELLS (incumbent RMSE > %.0f): n=%d ---' % (TAIL_THRESH, len(tail)))
    if tail:
        f = lambda r, idx: float(np.min(r['rmse'][list(idx)]))
        old_best = [f(r, range(r['n_base_cands'])) for r in tail]
        new_best = [f(r, range(len(r['rmse']))) for r in tail]
        print('  tail mean RMSE (incumbent)        = %.2f' % np.mean([r['rmse'][0] for r in tail]))
        print('  OLD pool: rescuable<15 = %3d/%3d  tail mean @oracle = %.2f   (ref 44/72, 12.69)'
              % (sum(1 for b in old_best if b < TAIL_THRESH), len(tail), np.mean(old_best)))
        print('  NEW pool: rescuable<15 = %3d/%3d  tail mean @oracle = %.2f'
              % (sum(1 for b in new_best if b < TAIL_THRESH), len(tail), np.mean(new_best)))

    # ---- THE CRUX: named single-branch tail wells --------------------------
    print('\n--- THE CRUX: named single-branch tail wells, well by well ---')
    print('  orcOLD = best over old pool; orcNEW = best over enlarged pool')
    print('  bestDip = dip of the best hypothesis candidate; brOld/brNew = branch counts')
    print('\n%-10s %6s %7s %7s %7s %6s %6s %9s %8s' %
          ('well', 'base', 'orcOLD', 'orcNEW', 'orcDIP', 'brOld', 'brNew', 'bestDip', 'ir'))
    for w in NAMED_TAIL:
        rr = [r for r in results if r['wid'] == w]
        if not rr:
            print('%-10s  (not in this run)' % w)
            continue
        r = rr[0]
        orc_old = float(np.min(r['rmse'][:r['n_base_cands']]))
        orc_new = float(np.min(r['rmse']))
        di = _mask_by_source(r, lambda s: s.startswith('hyp_dip'))
        orc_dip = float(np.min(r['rmse'][di])) if di != [0] else np.nan
        hi = [i for i, s in enumerate(r['source']) if str(s).startswith('hyp_')]
        bd = r['hyp_dip'][hi[int(np.argmin(r['rmse'][hi]))]] if hi else np.nan
        print('%-10s %6.1f %7.2f %7.2f %7.2f %6d %6d %9.4f %8.4f'
              % (w, r['rmse'][0], orc_old, orc_new, orc_dip,
                 r['n_branches'], r['n_branches_all'], bd, r['ir']))

    # ---- cost --------------------------------------------------------------
    secs = np.array([r['secs'] for r in results])
    nc = np.array([len(r['rmse']) for r in results])
    print('\n--- COST ---')
    print('  candidates/well : min=%d median=%.0f max=%d' % (nc.min(), np.median(nc), nc.max()))
    print('  wall-secs/well  : min=%.1f median=%.1f mean=%.1f max=%.1f'
          % (secs.min(), np.median(secs), secs.mean(), secs.max()))

    # ---- harness check vs production --------------------------------------
    if base_rmse_map:
        common = [r for r in results if r['wid'] in base_rmse_map]
        if common:
            d = np.array([abs(r['rmse'][0] - base_rmse_map[r['wid']]) for r in common])
            print('\n--- HARNESS CHECK vs repro_full_preds.npz (%d wells overlap) ---' % len(common))
            print('  |incumbent RMSE - stored B_sel_proj RMSE|: max=%.4g mean=%.4g' % (d.max(), d.mean()))
            if d.max() < 1e-6:
                print('  VERDICT: MATCH -- harness reproduces production B_sel_proj exactly.')
            elif n_seeds != 128:
                print('  VERDICT: mismatch EXPECTED -- n_seeds=%d != 128 production.' % n_seeds)
            else:
                print('  VERDICT: *** MISMATCH at n_seeds=128 -- HARNESS IS WRONG ***')


def save_npz(path, results):
    path = os.path.expanduser(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    readme = (
        'Multi-modal proposal candidates for the ROGII PF (rogii_multimodal.py).\n'
        'SCHEMA: a strict superset of topk_candidates.npz -- every key there exists\n'
        'here with the same meaning, plus the extra keys marked NEW below.\n'
        'Object arrays are indexed by well, aligned with `wids`.\n'
        '  wids[i]         : well id (str)\n'
        '  truth[i]        : (n_ev,) float32 ground-truth TVT on the eval rows\n'
        '  pred[i]         : (n_cand, n_ev) float32 projected TVT suffix per candidate\n'
        '  score_pf[i]     : (n_cand,) MEAN-NORMALISED PF posterior mass =\n'
        '                    logsumexp(member log-liks) - log(n_members).  NOTE: this\n'
        '                    DIFFERS from topk_candidates.npz, which stored the RAW\n'
        '                    logsumexp.  Normalisation is REQUIRED here because pools\n'
        '                    now have different member counts (128 baseline seeds vs\n'
        '                    seeds_per_hyp per hypothesis), and raw logsumexp grows\n'
        '                    with member count -- it would rank by pool size, not fit.\n'
        '                    The raw value is preserved as score_pf_raw.\n'
        '                    NaN for beam candidates.\n'
        '  score_pf_raw[i] : (n_cand,) NEW. raw logsumexp (old score_pf semantics).\n'
        '  score_gr[i]     : (n_cand,) uniform inference-legal path GR log-likelihood\n'
        '                    under the PF observation model (comparable across ALL\n'
        '                    candidates incl. beam).\n'
        '  rmse[i]         : (n_cand,) TRUE RMSE (ORACLE INFO -- never used to\n'
        '                    generate, order or filter candidates).\n'
        '  n_members[i]    : (n_cand,) number of PF seeds backing each candidate\n'
        '  mean_tvt[i]     : (n_cand,) mean TVT over eval rows (branch identity axis)\n'
        '  hyp_dip[i]      : (n_cand,) NEW. sustained dip r_h of the originating\n'
        '                    hypothesis (the AR(1) rate mean-reversion target).\n'
        '                    NaN for incumbent / baseline branches / beam.\n'
        '  hyp_off[i]      : (n_cand,) NEW. TVT anchor offset of the originating\n'
        '                    hypothesis (0.0 for the dip family). NaN as above.\n'
        '  source[i]       : (n_cand,) "incumbent" | "pf_branch" | "hyp_dip{h}"\n'
        '                    | "hyp_off{h}" | "beam{j}"\n'
        '  n_base_cands[i] : NEW. # leading candidates reproducing the OLD topk PF\n'
        '                    pool verbatim (= 1 incumbent + n_branches).\n'
        '  n_pf_cands[i]   : # leading candidates forming the FULL PF pool\n'
        '                    (= n_base_cands + hypothesis candidates). Indices\n'
        '                    >= n_pf_cands are standalone beam configs.\n'
        '  n_branches[i]   : # distinct BASELINE PF branches (old metric)\n'
        '  n_branches_all[i]: NEW. # distinct branches over ALL seeds (new metric)\n'
        '  n_hyps[i]       : NEW. # hypotheses generated for the well\n'
        '  ir[i]           : NEW. heel dip estimate used to centre the dip grid\n'
        '  variant[i]      : selector variant string chosen for the well\n'
        'ORDERING: index 0 is always the incumbent (== production B_sel_proj).\n'
        '1..n_base_cands-1 are baseline PF branches by posterior mass DESC.\n'
        'n_base_cands..n_pf_cands-1 are hypothesis candidates by mass DESC.\n'
        'Beam candidates follow. rogii_rerank.py consumes 0..n_pf_cands-1 unchanged.\n'
    )
    obj = lambda k: np.array([r[k] for r in results], dtype=object)
    np.savez_compressed(
        path,
        readme=np.array(readme),
        wids=np.array([r['wid'] for r in results]),
        n_pf_cands=np.array([r['n_pf_cands'] for r in results]),
        n_base_cands=np.array([r['n_base_cands'] for r in results]),
        n_branches=np.array([r['n_branches'] for r in results]),
        n_branches_all=np.array([r['n_branches_all'] for r in results]),
        n_hyps=np.array([r['n_hyps'] for r in results]),
        ir=np.array([r['ir'] for r in results]),
        variant=np.array([r['variant'] for r in results]),
        truth=obj('truth'), pred=obj('pred'), score_pf=obj('score_pf'),
        score_pf_raw=obj('score_pf_raw'), score_gr=obj('score_gr'), rmse=obj('rmse'),
        n_members=obj('n_members'), mean_tvt=obj('mean_tvt'),
        hyp_dip=obj('hyp_dip'), hyp_off=obj('hyp_off'), source=obj('source'),
    )
    print('\nsaved candidates to', path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_wells', type=int, default=20, help='0 = all wells')
    ap.add_argument('--n_seeds', type=int, default=128, help='baseline seeds (incumbent)')
    ap.add_argument('--n_particles', type=int, default=500)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--dedupe_ft', type=float, default=3.0)
    ap.add_argument('--seeds_per_hyp', type=int, default=8)
    ap.add_argument('--n_dip', type=int, default=33, help='dip-grid hypotheses (0=off)')
    ap.add_argument('--dip_span', type=float, default=0.12,
                    help='grid spans ir +/- dip_span. NOTE rate_mean is a PRIOR PULL, '
                         'not the realised dip, so the USEFUL range is much wider than '
                         'the true-dip range (p99(|true_dip-ir|)=0.0485 over 773). '
                         'Measured: the winning rate_mean is typically 2-3x the true '
                         'dip, because the GR likelihood + the AR(1) drag pull the '
                         'realised dip back down. Span was raised 0.05 -> 0.08 -> 0.12 '
                         'because at each value the optimum was still landing ON the '
                         'boundary for several wells (5/20 at span=0.08, in BOTH '
                         'directions) -- i.e. the grid was clipping, a design defect, '
                         'not a tuning preference.')
    ap.add_argument('--n_off', type=int, default=4, help='NCC anchor-offset hypotheses (0=off)')
    ap.add_argument('--wells', type=str, default='')
    ap.add_argument('--no_beam', action='store_true')
    ap.add_argument('--save', type=str, default='')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--base_npz', type=str, default='~/scratch/rogii/repro/repro_full_preds.npz')
    args = ap.parse_args()

    from joblib import Parallel, delayed

    root = data_root()
    print('data_root:', root, flush=True)
    t0 = time.time()
    ds = load_dataset(root, 'train')
    wids = sorted(ds.keys())
    print('loaded %d wells in %.1fs' % (len(wids), time.time() - t0), flush=True)

    base_map = {}
    bp = os.path.expanduser(args.base_npz)
    if os.path.exists(bp):
        d = np.load(bp, allow_pickle=True)
        for w, c, p, t in zip(d['wids'], d['cfgs'], d['preds'], d['truths']):
            if c == 'B_sel_proj':
                base_map[str(w)] = _rmse(np.asarray(p, float), np.asarray(t, float))
        print('loaded base B_sel_proj RMSE for %d wells from %s' % (len(base_map), bp), flush=True)

    forced = [w for w in args.wells.split(',') if w]
    if args.n_wells > 0:
        rng = np.random.default_rng(args.seed)
        pool = [w for w in wids if w not in forced]
        pick = list(rng.choice(pool, size=max(0, min(args.n_wells - len(forced), len(pool))),
                               replace=False))
        wids = forced + pick
    n_hyp_est = args.n_dip + args.n_off
    print('processing %d wells | baseline seeds=%d particles=%d dedupe=%.1fft' %
          (len(wids), args.n_seeds, args.n_particles, args.dedupe_ft), flush=True)
    print('hypotheses/well ~= %d (dip=%d span=+/-%.3f, ncc_off=%d) x %d seeds each'
          % (n_hyp_est, args.n_dip, args.dip_span, args.n_off, args.seeds_per_hyp), flush=True)
    print('total PF runs/well ~= %d baseline + %d hypothesis = %d (old pipeline: %d)'
          % (args.n_seeds, n_hyp_est * args.seeds_per_hyp,
             args.n_seeds + n_hyp_est * args.seeds_per_hyp, args.n_seeds), flush=True)

    t0 = time.time()
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(process_well)(ds[w], args.n_seeds, args.n_particles, args.dedupe_ft,
                              args.seeds_per_hyp, args.n_dip, args.dip_span, args.n_off,
                              not args.no_beam)
        for w in wids)
    results = [r for r in results if r is not None]
    dt = time.time() - t0
    print('\nprocessed %d wells in %.1fs (%.2fs/well wall, jobs=%d)'
          % (len(results), dt, dt / max(len(results), 1), args.jobs), flush=True)

    report(results, base_map, n_seeds=args.n_seeds)
    if args.save:
        save_npz(args.save, results)


if __name__ == '__main__':
    main()
