"""Top-k branch ORACLE diagnostic for the ROGII PF selector.

PIVOTAL QUESTION
----------------
Does the PF's own candidate pool already CONTAIN a near-correct branch (=> the
problem is a discrete ranking problem, tractable), or is the correct branch
never generated (=> the proposal distribution itself must be replaced)?

WHAT THE PF ACTUALLY MAINTAINS  (verified by reading src/tvt/rogii_repro.py)
---------------------------------------------------------------------------
`run_pf_lik_ensemble_scales` runs the PF `n_seeds` (=128) times with seeds
0..127.  Each seed is an INDEPENDENT particle filter that returns one full TVT
trajectory + one scalar log-likelihood.  The 128 trajectories are then collapsed
by a SOFT likelihood-weighted average:
      w_s = exp((ll_s - max ll) / scale);  pred = sum_s w_s * pred_s
There is NO argmax, and no top-k structure: a single PF run internally resamples
its 500 particles down to (typically) one mode, so the candidate pool is the
128 SEED-LEVEL trajectories, not the particles.  The 14 beam-search configs form
a second, separate pool (averaged into `beam_mean`).

So "retain the top-k candidates" is NOT natively defined by the implementation.
This script defines it in the only faithful way available: cluster the 128 seed
trajectories into DISTINCT BRANCHES by their mean TVT over the eval rows
(single-linkage, gap > --dedupe_ft, default 3 ft), and treat each cluster as one
candidate branch whose prediction is the SAME likelihood-weighted blend the
pipeline uses, restricted to that cluster's members.

CANDIDATE CONSTRUCTION (per well)
---------------------------------
  rank 0  : the INCUMBENT -- bit-for-bit the existing `B_sel_proj` prediction
            (blend over ALL 128 seeds -> selector variant -> projection).
            Forced to rank 0 so that Oracle@1 reproduces the published 10.14.
  rank 1+ : one candidate per DISTINCT PF BRANCH, ordered by that branch's
            posterior mass (logsumexp of its members' log-liks) descending.
            Each branch gets the SAME selector-variant blend (beam/hold weights)
            and the SAME structural projection as the incumbent, so every
            candidate is a full TVT suffix directly comparable to B_sel_proj.
  extra   : each of the 14 beam configs as a standalone candidate
            (source='beam'), reported SEPARATELY -- these are not part of the
            PF pool and do not enter the primary Oracle@k table.

LEAKAGE
-------
Candidate GENERATION uses only the well's own visible heel (TVT_input) + its own
typewell -- identical to inference.  Ground truth is used ONLY to score
candidates after the fact (that is what makes it an oracle) and NEVER to
generate, filter, cluster, or order them.

HONESTY NOTE ON THE Oracle@1 CHECK
----------------------------------
Oracle@1 == B_sel_proj holds BY CONSTRUCTION (the incumbent is pinned at rank
0).  It therefore validates that this harness reproduces the production pipeline
end-to-end (data, masking, variant selection, projection) -- it does NOT
validate the branch ranking.  Treat it as a harness check, nothing more.

Usage:
  python rogii_topk_oracle.py --n_wells 16 --jobs 8 --wells 1b1eba53,86454a6f
  python rogii_topk_oracle.py --n_wells 0 --jobs 24 \
      --save ~/scratch/rogii/repro/topk_candidates.npz
"""
from __future__ import annotations
import os, sys, time, json, argparse
import numpy as np

sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))

from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R

KS = (1, 2, 3, 5, 10)
TAIL_THRESH = 15.0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _tw_arrays(tw):
    s = tw.sort_values('TVT')
    return (s['TVT'].to_numpy(float),
            s['GR'].fillna(s['GR'].mean()).to_numpy(float))


def _gr_sigma(hw, tw_tvt, tw_gr):
    """Reproduce the PF's own GR noise scale `gs` (rogii_repro.run_particle_filter
    lines: gs = clip(nanstd(heel GR - typewell GR at heel TVT), 10, 60))."""
    kn = hw[hw['TVT_input'].notna()]
    tw_at_k = np.interp(kn['TVT_input'].to_numpy(float), tw_tvt, tw_gr)
    return float(np.clip(np.nanstd(kn['GR'].fillna(0).to_numpy(float) - tw_at_k), 10., 60.))


def _path_gr_loglik(tvt_ev, gr_ev, tw_tvt, tw_gr, gs):
    """Uniform, inference-legal score for ANY candidate path: the PF's own
    observation model evaluated along the candidate trajectory over eval rows.
    Uses only lateral GR + typewell -> no ground truth."""
    eg = np.interp(tvt_ev, tw_tvt, tw_gr)
    d = (gr_ev - eg) / gs
    return float(-0.5 * np.minimum(d * d, 600.).sum())


def _logsumexp(a):
    a = np.asarray(a, float)
    m = a.max()
    return float(m + np.log(np.exp(a - m).sum()))


def _cluster_1d(vals, gap):
    """Single-linkage 1-D clustering: sort, cut wherever the successive gap
    exceeds `gap`. Returns an integer label per input element."""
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


# ---------------------------------------------------------------------------
# per-well candidate generation
# ---------------------------------------------------------------------------
def process_well(wd, n_seeds, n_particles, dedupe_ft, with_beam=True):
    hw = wd.features.copy().reset_index(drop=True)
    tw = wd.typewell.copy()
    tvt_in = hw['TVT_input'].to_numpy(float)
    ev_mask = ~np.isfinite(tvt_in)
    ev_idx = np.flatnonzero(ev_mask)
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
    except Exception:
        return None

    _, variant, _, _ = R.selector_well_code(hw)
    scale, beam_w, hold_w = R.parse_selector_variant(variant)

    tw_tvt, tw_gr = _tw_arrays(tw)
    gs = _gr_sigma(hw, tw_tvt, tw_gr)
    gr_ev = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).to_numpy(float)[ev_idx]

    def finish(base_full):
        """Apply the production selector-variant blend + structural projection
        to a full-length base trajectory -> projected TVT on eval rows."""
        pred = (1.0 - beam_w) * np.asarray(base_full, float) + beam_w * np.asarray(tvt_beam, float)
        pred = (1.0 - hold_w) * pred + hold_w * last_tvt
        return np.asarray(R.apply_projection(hw, ev_idx, pred[ev_idx]), float)

    cands = []   # dicts: pred, score_pf, score_gr, source, n_members, mean_tvt

    # ---- rank 0: the incumbent (exactly the B_sel_proj production path) -----
    incumbent = R.apply_projection(
        hw, ev_idx,
        R.apply_selector_variant(variant, pf_by_scale, tvt_beam, last_tvt, hw=hw, tw=tw)[ev_idx])
    incumbent = np.asarray(incumbent, float)
    cands.append(dict(pred=incumbent, score_pf=_logsumexp(liks), n_members=int(n_seeds),
                      source='incumbent',
                      mean_tvt=float(np.mean(pred_arr[:, ev_idx])),
                      score_gr=_path_gr_loglik(incumbent, gr_ev, tw_tvt, tw_gr, gs)))

    # ---- rank 1+: distinct PF branches -------------------------------------
    seed_mean = pred_arr[:, ev_idx].mean(1)          # branch identity axis
    lab = _cluster_1d(seed_mean, dedupe_ft)
    branches = []
    for c in range(lab.max() + 1):
        m = lab == c
        lm = liks[m]
        wts = np.exp((lm - lm.max()) / float(scale))
        wts = wts / wts.sum()
        base_full = (wts[:, None] * pred_arr[m]).sum(0)
        p = finish(base_full)
        branches.append(dict(pred=p, score_pf=_logsumexp(lm), n_members=int(m.sum()),
                             source='pf_branch', mean_tvt=float(seed_mean[m].mean()),
                             spread=float(seed_mean[m].std()),
                             score_gr=_path_gr_loglik(p, gr_ev, tw_tvt, tw_gr, gs)))
    # PF's OWN ordering: posterior mass descending. No ground truth involved.
    branches.sort(key=lambda d: -d['score_pf'])
    cands.extend(branches)

    n_pf_cands = len(cands)

    # ---- extra pool: standalone beam configs (reported separately) ----------
    if with_beam:
        gr_all = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).to_numpy(float)
        hgr = gr_all[ev_idx]
        for i, (bs, mc, es, r) in enumerate(R.BEAM_CONFIGS):
            bpath = R.beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs, mc, es, r)
            full = tvt_in.copy()
            full[ev_idx] = bpath
            pred = (1.0 - hold_w) * full + hold_w * last_tvt
            p = np.asarray(R.apply_projection(hw, ev_idx, pred[ev_idx]), float)
            cands.append(dict(pred=p, score_pf=np.nan, n_members=1, source=f'beam{i}',
                              mean_tvt=float(np.mean(bpath)),
                              score_gr=_path_gr_loglik(p, gr_ev, tw_tvt, tw_gr, gs)))

    # ---- ORACLE SCORING (ground truth enters ONLY here) --------------------
    for c in cands:
        c['rmse'] = _rmse(c['pred'], truth)

    return dict(
        wid=wd.well_id,
        truth=truth.astype(np.float32),
        n_pf_cands=n_pf_cands,
        n_branches=len(branches),
        variant=variant,
        pred=np.stack([c['pred'] for c in cands]).astype(np.float32),
        score_pf=np.array([c['score_pf'] for c in cands], float),
        score_gr=np.array([c['score_gr'] for c in cands], float),
        rmse=np.array([c['rmse'] for c in cands], float),
        n_members=np.array([c['n_members'] for c in cands], int),
        mean_tvt=np.array([c['mean_tvt'] for c in cands], float),
        source=np.array([c['source'] for c in cands]),
    )


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def oracle_pooled(results, k, pf_only=True):
    """Pooled RMSE when, per well, we pick the SSE-minimising candidate among
    the first k candidates in the PF's OWN ordering (incumbent pinned at 0)."""
    sse = 0.0; n = 0
    for r in results:
        lim = r['n_pf_cands'] if pf_only else len(r['rmse'])
        idx = np.arange(min(k, lim))
        t = r['truth'].astype(float)
        best = min(float(np.sum((r['pred'][i].astype(float) - t) ** 2)) for i in idx)
        sse += best; n += t.size
    return float(np.sqrt(sse / n))


def report(results, base_rmse_map=None, n_seeds=128):
    n_ev = sum(r['truth'].size for r in results)
    print(f'\nwells={len(results)}  eval_rows={n_ev}', flush=True)

    nb = np.array([r['n_branches'] for r in results])
    print('\n--- DISTINCT PF BRANCHES PER WELL (128 seeds, dedupe by mean TVT) ---')
    print('  min=%d  median=%.1f  mean=%.2f  max=%d' % (nb.min(), np.median(nb), nb.mean(), nb.max()))
    vals, cnts = np.unique(nb, return_counts=True)
    print('  histogram n_branches:count -> ' + ', '.join(f'{v}:{c}' for v, c in zip(vals, cnts)))

    base = np.array([r['rmse'][0] for r in results])
    print('\n--- ORACLE@k, PF POOL (incumbent @rank0 + PF branches) ---')
    for k in KS:
        print('  Oracle@%-2d pooled RMSE = %.4f' % (k, oracle_pooled(results, k, True)))
    print('  (Oracle@1 must equal the production B_sel_proj = 10.1420 on the full 773)')
    print('\n--- ORACLE@k, PF POOL + 14 standalone beam candidates ---')
    for k in KS:
        print('  Oracle@%-2d pooled RMSE = %.4f' % (k, oracle_pooled(results, k, False)))
    allk = max(len(r['rmse']) for r in results)
    print('  Oracle@ALL(%d) pooled RMSE = %.4f' % (allk, oracle_pooled(results, 10 ** 6, False)))

    # ---- tail analysis -----------------------------------------------------
    tail = [r for r in results if r['rmse'][0] > TAIL_THRESH]
    print(f'\n--- TAIL WELLS (incumbent RMSE > {TAIL_THRESH}): n={len(tail)} ---')
    if tail:
        print('  tail mean RMSE (incumbent) = %.2f' % np.mean([r['rmse'][0] for r in tail]))
        for k in KS:
            resc = 0; means = []
            for r in tail:
                lim = min(k, r['n_pf_cands'])
                best = float(np.min(r['rmse'][:lim]))
                means.append(best)
                if best < TAIL_THRESH:
                    resc += 1
            print('  k=%-2d  rescuable@k = %3d/%3d (%5.1f%%)   tail mean RMSE @oracle = %.2f'
                  % (k, resc, len(tail), 100.0 * resc / len(tail), np.mean(means)))
        # with beam pool
        resc = sum(1 for r in tail if float(np.min(r['rmse'])) < TAIL_THRESH)
        print('  ALL candidates incl. beam: rescuable = %d/%d ; tail mean @oracle = %.2f'
              % (resc, len(tail), np.mean([float(np.min(r['rmse'])) for r in tail])))

        # ---- rank of the oracle-best candidate under the PF's OWN score ----
        print('\n--- RANK of oracle-best PF candidate under the PF\'s own ordering ---')
        ranks = []
        for r in tail:
            lim = r['n_pf_cands']
            ranks.append(int(np.argmin(r['rmse'][:lim])))
        ranks = np.array(ranks)
        for k in KS:
            print('  oracle-best within first %-2d : %3d/%3d' % (k, int((ranks < k).sum()), len(ranks)))
        print('  rank histogram -> ' + ', '.join(
            f'{v}:{c}' for v, c in zip(*np.unique(ranks, return_counts=True))))

        print('\n  base    = incumbent (B_sel_proj) RMSE')
        print('  orcPF   = best RMSE over the PF pool (oracle)')
        print('  nBr     = # distinct PF branches')
        print('  orcRank = rank of the oracle-best candidate under the PF\'s OWN ordering')
        print('  grPick  = RMSE of the candidate the inference-legal GR score would pick')
        print('  brSpan  = max-min mean TVT across branches (ft): branch diversity')
        print('\n%-10s %6s %6s %5s %7s %7s %7s' %
              ('well', 'base', 'orcPF', 'nBr', 'orcRank', 'grPick', 'brSpan'))
        for r in sorted(tail, key=lambda r: -r['rmse'][0])[:20]:
            lim = r['n_pf_cands']
            orank = int(np.argmin(r['rmse'][:lim]))
            gr_pick = int(np.argmax(r['score_gr'][:lim]))
            mt = r['mean_tvt'][1:lim]
            span = float(mt.max() - mt.min()) if len(mt) else 0.0
            print('%-10s %6.1f %6.1f %5d %7d %7.1f %7.1f' %
                  (r['wid'], r['rmse'][0], float(np.min(r['rmse'][:lim])), r['n_branches'],
                   orank, float(r['rmse'][gr_pick]), span))

    if base_rmse_map:
        common = [r for r in results if r['wid'] in base_rmse_map]
        if common:
            d = np.array([abs(r['rmse'][0] - base_rmse_map[r['wid']]) for r in common])
            print('\n--- HARNESS CHECK vs repro_full_preds.npz (%d wells overlap) ---' % len(common))
            print('  |incumbent RMSE - stored B_sel_proj RMSE|: max=%.4g  mean=%.4g' % (d.max(), d.mean()))
            if d.max() < 1e-6:
                print('  VERDICT: MATCH -- harness reproduces production B_sel_proj exactly.')
            elif n_seeds != 128:
                print('  VERDICT: mismatch EXPECTED -- n_seeds=%d, but the stored production run\n'
                      '           used n_seeds=128. The incumbent is a different (smaller) PF\n'
                      '           ensemble, so it legitimately differs. Re-run with --n_seeds 128\n'
                      '           for the real check. Oracle numbers below are still internally\n'
                      '           consistent but NOT comparable to the published 10.1420.' % n_seeds)
            else:
                print('  VERDICT: *** MISMATCH at n_seeds=128 -- HARNESS IS WRONG,'
                      ' DO NOT TRUST THESE NUMBERS ***')


def save_npz(path, results):
    path = os.path.expanduser(path)
    readme = (
        'Top-k PF branch candidates for the ROGII selector (rogii_topk_oracle.py).\n'
        'Arrays are object arrays indexed by well, aligned with `wids`.\n'
        '  wids[i]        : well id (str)\n'
        '  truth[i]       : (n_ev,) float32 ground-truth TVT on the eval rows\n'
        '  pred[i]        : (n_cand, n_ev) float32 projected TVT suffix per candidate\n'
        '  score_pf[i]    : (n_cand,) PF posterior mass = logsumexp of member seed\n'
        '                   log-liks. NaN for beam candidates. rank0=incumbent=all seeds.\n'
        '  score_gr[i]    : (n_cand,) uniform inference-legal path GR log-likelihood\n'
        '                   under the PF observation model (comparable across ALL\n'
        '                   candidates incl. beam).\n'
        '  rmse[i]        : (n_cand,) TRUE RMSE of each candidate (ORACLE INFO --\n'
        '                   never used to generate/order candidates).\n'
        '  n_members[i]   : (n_cand,) number of PF seeds backing each candidate\n'
        '  mean_tvt[i]    : (n_cand,) mean TVT over eval rows (branch identity axis)\n'
        '  source[i]      : (n_cand,) "incumbent" | "pf_branch" | "beam{j}"\n'
        '  n_pf_cands[i]  : # of leading candidates forming the PF pool\n'
        '                   (= 1 incumbent + n_branches). Candidates at index\n'
        '                   >= n_pf_cands are standalone beam configs.\n'
        '  n_branches[i]  : # of DISTINCT PF branches found\n'
        '  variant[i]     : selector variant string chosen for the well\n'
        'ORDERING: index 0 is always the incumbent (== production B_sel_proj).\n'
        'Indices 1..n_pf_cands-1 are PF branches sorted by posterior mass DESC\n'
        '(the PF\'s own ordering, ground-truth-free). Beam candidates follow.\n'
    )
    obj = lambda key: np.array([r[key] for r in results], dtype=object)
    np.savez_compressed(
        path,
        readme=np.array(readme),
        wids=np.array([r['wid'] for r in results]),
        n_pf_cands=np.array([r['n_pf_cands'] for r in results]),
        n_branches=np.array([r['n_branches'] for r in results]),
        variant=np.array([r['variant'] for r in results]),
        truth=obj('truth'), pred=obj('pred'), score_pf=obj('score_pf'),
        score_gr=obj('score_gr'), rmse=obj('rmse'), n_members=obj('n_members'),
        mean_tvt=obj('mean_tvt'), source=obj('source'),
    )
    print('\nsaved candidates to', path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_wells', type=int, default=16, help='0 = all wells')
    ap.add_argument('--n_seeds', type=int, default=128)
    ap.add_argument('--n_particles', type=int, default=500)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--dedupe_ft', type=float, default=3.0)
    ap.add_argument('--wells', type=str, default='', help='comma-separated well ids to force-include')
    ap.add_argument('--no_beam', action='store_true')
    ap.add_argument('--save', type=str, default='')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--base_npz', type=str,
                    default='~/scratch/rogii/repro/repro_full_preds.npz')
    args = ap.parse_args()

    from joblib import Parallel, delayed

    root = data_root()
    print('data_root:', root, flush=True)
    t0 = time.time()
    ds = load_dataset(root, 'train')
    wids = sorted(ds.keys())
    print(f'loaded {len(wids)} wells in {time.time()-t0:.1f}s', flush=True)

    # harness cross-check map from the existing production run
    base_map = {}
    bp = os.path.expanduser(args.base_npz)
    if os.path.exists(bp):
        d = np.load(bp, allow_pickle=True)
        for w, c, p, t in zip(d['wids'], d['cfgs'], d['preds'], d['truths']):
            if c == 'B_sel_proj':
                base_map[str(w)] = _rmse(np.asarray(p, float), np.asarray(t, float))
        print(f'loaded base B_sel_proj RMSE for {len(base_map)} wells from {bp}', flush=True)

    forced = [w for w in args.wells.split(',') if w]
    if args.n_wells > 0:
        rng = np.random.default_rng(args.seed)
        pool = [w for w in wids if w not in forced]
        pick = list(rng.choice(pool, size=max(0, min(args.n_wells - len(forced), len(pool))),
                               replace=False))
        wids = forced + pick
    print(f'processing {len(wids)} wells | seeds={args.n_seeds} particles={args.n_particles} '
          f'dedupe={args.dedupe_ft}ft', flush=True)

    t0 = time.time()
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(process_well)(ds[w], args.n_seeds, args.n_particles, args.dedupe_ft,
                              not args.no_beam)
        for w in wids)
    results = [r for r in results if r is not None]
    dt = time.time() - t0
    print(f'processed {len(results)} wells in {dt:.1f}s ({dt/max(len(results),1):.2f}s/well)', flush=True)

    report(results, base_map, n_seeds=args.n_seeds)
    if args.save:
        save_npz(args.save, results)


if __name__ == '__main__':
    main()
