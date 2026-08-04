"""Apply the notebook's PREFIX-VERIFIED ("gold") branch selection on top of the
PF selector + structural projection base (B_sel_proj), on OUR CV. Reports pooled
RMSE and per-well tail rescue vs the 10.14 baseline.

Self-contained per well: candidate generation + heel cut-validation use only the
well's own visible heel (TVT_input) + MD/X/Y/Z/GR + its typewell. No suffix truth,
no formation tops (surface/contact candidates are excluded -- see gold_prefix.py).

Configs produced per well:
  base            : selector + projection            (== B_sel_proj, the 10.14 baseline)
  gold_conservative/balanced/aggressive : faithful bounded ramped move toward the
                    heel-verified winning candidate (notebook profiles)
  gate_switch     : HARD switch of the suffix to the winning candidate when the
                    balanced gate passes (else base) -- an ablation of the bounded move
  gate_switch_agg : same but with the aggressive gate

Usage:
  python rogii_gold_cv.py --wells_file tail_wells.json --cal_seeds 16 --final_seeds 32 --jobs 24
  python rogii_gold_cv.py --n_wells 0 --cal_seeds 24 --final_seeds 48 --jobs 24 --save out.npz
"""
import os, sys, time, argparse, json
import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R
from tvt import gold_prefix as G

VARIANTS = G._gold_variant_grid()


def _hw_tw(wd):
    hw = wd.features.copy().reset_index(drop=True)
    tw = wd.typewell.copy()
    return hw, tw


def process_well(wd, cal_seeds, final_seeds, particles, base_seeds):
    hw, tw = _hw_tw(wd)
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
        pf_by_scale = R.run_pf_lik_ensemble_scales(hw, tw, n_particles=particles, n_seeds=base_seeds)
        tvt_beam = R.run_beam_ensemble(hw, tw)
    except Exception:
        return None
    _, variant, _, _ = R.selector_well_code(hw)
    sel_ev = R.apply_selector_variant(variant, pf_by_scale, tvt_beam, last_tvt, hw=hw, tw=tw)[ev_idx]
    base_ev = R.apply_projection(hw, ev_idx, sel_ev)   # == B_sel_proj

    out = {'base': (base_ev, truth)}
    diag = dict(status='none', best_name='', gain=np.nan, consistency=np.nan,
                alpha_bal=0.0, alpha_agg=0.0, switched=0)

    try:
        rep = G.gold_calibrate_well(hw, tw, VARIANTS, cut_fracs=G.GOLD_CUT_FRACS,
                                    cal_seeds=cal_seeds, particles=particles, include_pf=True)
    except Exception as e:
        rep = dict(status='error', error=str(e))
    if rep is None:
        rep = dict(status='none')

    cand_ev = None
    if rep.get('status') == 'ok':
        best_name = rep['best_name']
        need_pf = str(best_name).startswith('pf|')
        try:
            pool_final = G._gold_candidate_pool(hw, tw, VARIANTS, include_pf=need_pf,
                                                n_seeds=final_seeds, particles=particles)
        except Exception:
            pool_final = {}
        if best_name in pool_final:
            arr = np.asarray(pool_final[best_name], float)
            cand_ev = arr[ev_idx]
        diag.update(status='ok', best_name=str(best_name), gain=float(rep.get('gain', np.nan)),
                    consistency=float(rep.get('consistency', np.nan)))
    else:
        diag['status'] = str(rep.get('status', 'none'))

    for prof in ('conservative', 'balanced', 'aggressive'):
        if cand_ev is not None:
            moved, alpha, _ = G.gold_apply_move(base_ev, cand_ev, rep, prof)
        else:
            moved, alpha = base_ev, 0.0
        out[f'gold_{prof}'] = (moved, truth)
        if prof == 'balanced':
            diag['alpha_bal'] = float(alpha)
        if prof == 'aggressive':
            diag['alpha_agg'] = float(alpha)

    # hard-switch ablations (full replacement when gate passes)
    if cand_ev is not None and diag['alpha_bal'] > 0:
        out['gate_switch'] = (cand_ev.copy(), truth)
        diag['switched'] = 1
    else:
        out['gate_switch'] = (base_ev, truth)
    if cand_ev is not None and diag['alpha_agg'] > 0:
        out['gate_switch_agg'] = (cand_ev.copy(), truth)
    else:
        out['gate_switch_agg'] = (base_ev, truth)

    return (wd.well_id, out, diag)


def pooled(pairs):
    sse = 0.0; n = 0
    for pred, truth in pairs:
        e = np.asarray(pred, float) - np.asarray(truth, float)
        sse += float(np.sum(e * e)); n += e.size
    return float(np.sqrt(sse / n)) if n else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_wells', type=int, default=0)
    ap.add_argument('--wells_file', type=str, default='')
    ap.add_argument('--cal_seeds', type=int, default=24)
    ap.add_argument('--final_seeds', type=int, default=48)
    ap.add_argument('--base_seeds', type=int, default=128)
    ap.add_argument('--n_particles', type=int, default=500)
    ap.add_argument('--jobs', type=int, default=24)
    ap.add_argument('--save', type=str, default='')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    root = data_root(); print('data_root:', root, flush=True)
    t0 = time.time(); ds = load_dataset(root, 'train')
    wids = sorted(ds.keys())
    print(f'loaded {len(wids)} wells in {time.time()-t0:.1f}s', flush=True)
    if args.wells_file:
        sel = set(json.load(open(args.wells_file)))
        extra = [w for w in wids if w not in sel]
        rng = np.random.default_rng(args.seed)
        good = list(rng.choice(extra, size=min(30, len(extra)), replace=False))
        wids = [w for w in wids if w in sel] + good
        print(f'wells_file: {len(sel)} tail + {len(good)} good = {len(wids)}', flush=True)
    elif args.n_wells > 0:
        rng = np.random.default_rng(args.seed)
        wids = list(rng.choice(wids, size=min(args.n_wells, len(wids)), replace=False))
    print(f'processing {len(wids)} wells | cal_seeds={args.cal_seeds} final_seeds={args.final_seeds} base_seeds={args.base_seeds}', flush=True)

    t0 = time.time()
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(process_well)(ds[w], args.cal_seeds, args.final_seeds, args.n_particles, args.base_seeds)
        for w in wids)
    results = [r for r in results if r is not None]
    dt = time.time() - t0
    print(f'processed {len(results)} wells in {dt:.1f}s ({dt/max(len(results),1):.2f}s/well)', flush=True)

    configs = {}
    for wid, out, diag in results:
        for cfg, pair in out.items():
            configs.setdefault(cfg, []).append(pair)

    print('\n================ POOLED RMSE BY CONFIG ================', flush=True)
    order = ['base', 'gold_conservative', 'gold_balanced', 'gold_aggressive', 'gate_switch', 'gate_switch_agg']
    for cfg in order:
        if cfg in configs:
            print(f'  {cfg:20s} : {pooled(configs[cfg]):.4f}   (n_wells={len(configs[cfg])})', flush=True)
    print('======================================================', flush=True)

    # per-well rescue analysis on the tail (base RMSE > 15)
    def perwell(cfg):
        return {wid: float(np.sqrt(np.mean((np.asarray(o[cfg][0], float) - np.asarray(o[cfg][1], float)) ** 2)))
                for wid, o, d in results if cfg in o}
    pw_base = perwell('base')
    tail = [w for w, v in pw_base.items() if v > 15]
    print(f'\n=== tail wells (base RMSE>15): {len(tail)} ===', flush=True)
    for cfg in order:
        if cfg not in configs:
            continue
        pw = perwell(cfg)
        allv = np.array(list(pw.values()))
        tv = np.array([pw[w] for w in tail if w in pw])
        rescued = int(sum(pw[w] < 15 for w in tail if w in pw))
        print(f'  {cfg:20s}: all[max={allv.max():6.2f} p90={np.percentile(allv,90):5.2f} n>20={int((allv>20).sum()):3d}] '
              f'tail[mean={tv.mean():5.2f} rescued<15={rescued}/{len(tail)}]', flush=True)

    # diag: how the gate behaved on the tail
    print('\n=== gate diagnostics on tail wells ===', flush=True)
    dmap = {wid: d for wid, o, d in results}
    npoly = sum(1 for w in tail if str(dmap[w].get('best_name', '')).startswith('poly_'))
    nsw = sum(dmap[w].get('switched', 0) for w in tail)
    print(f'  tail wells whose heel-winner is a poly_ candidate: {npoly}/{len(tail)}', flush=True)
    print(f'  tail wells the balanced gate switched: {nsw}/{len(tail)}', flush=True)

    if args.save:
        rows = []
        for wid, out, diag in results:
            for cfg, (pred, truth) in out.items():
                rows.append((wid, cfg, np.asarray(pred, float), np.asarray(truth, float)))
        np.savez_compressed(args.save,
                            wids=np.array([r[0] for r in rows]),
                            cfgs=np.array([r[1] for r in rows]),
                            preds=np.array([r[2] for r in rows], dtype=object),
                            truths=np.array([r[3] for r in rows], dtype=object),
                            diag=np.array([json.dumps(d) for _, _, d in results], dtype=object),
                            diag_wids=np.array([w for w, _, _ in results]))
        print('saved to', args.save, flush=True)


if __name__ == '__main__':
    main()
