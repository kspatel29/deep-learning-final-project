"""Run the ported ROGII selector+projection pipeline on OUR CV and report
pooled RMSE per config (ablation). Per-well & self-contained, so we can run on
all wells directly (no fold training needed for these components).

Usage:
  python rogii_repro_cv.py --n_wells 40 --n_seeds 24 --jobs 8
  python rogii_repro_cv.py --n_wells 0  --n_seeds 128 --jobs 8   # full 773
"""
import os, sys, time, argparse
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))


from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R


def _hw_tw(wd):
    hw = wd.features.copy()
    hw = hw.reset_index(drop=True)
    tw = wd.typewell.copy()
    return hw, tw


def gr_datum_shift(hw, tw, base_ev, ev_idx, dz_range=20.0, dz_step=0.5):
    """Heel-calibrated GR datum-shift alignment (notebook MD3 J(Delta)).
    Fit (alpha,beta) on heel, map GR to typewell scale, search vertical shift
    Delta over eval rows minimizing robust clipped GR mismatch; return shifted base."""
    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)
    tvt_in = hw['TVT_input'].to_numpy(float)
    gr = hw['GR'].interpolate(limit_direction='both').to_numpy(float)
    heel = np.isfinite(tvt_in) & np.isfinite(gr)
    if heel.sum() < 40:
        return base_ev
    ref = np.interp(tvt_in[heel], tw_tvt, tw_gr)
    A = np.column_stack([ref, np.ones_like(ref)])
    try:
        alpha, beta = np.linalg.lstsq(A, gr[heel], rcond=None)[0]
    except Exception:
        return base_ev
    if not (0.25 <= alpha <= 4.0) or abs(beta) > 500.0:
        return base_ev
    gr_ev = gr[ev_idx]
    ok = np.isfinite(gr_ev)
    if ok.sum() < 80:
        return base_ev
    g_tilde = (gr_ev - beta) / max(alpha, 1e-9)
    # robust scale from heel residuals
    cal_heel = (gr[heel] - beta) / max(alpha, 1e-9) - ref
    s = np.nanmedian(np.abs(cal_heel - np.nanmedian(cal_heel))) * 1.4826
    s = float(max(s, 8.0))
    deltas = np.arange(-dz_range, dz_range + 1e-9, dz_step)
    best_d, best_j = 0.0, np.inf
    for d in deltas:
        pred_gr = np.interp(base_ev[ok] + d, tw_tvt, tw_gr)
        z = np.clip((g_tilde[ok] - pred_gr) / s, -6.0, 6.0)
        j = float(np.mean(z * z))
        if j < best_j:
            best_j, best_d = j, d
    return base_ev + best_d


def process_well(wd, n_seeds, n_particles, do_datum=False, tree_resid_ev=None):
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
    persist = np.full(len(ev_idx), last_tvt)

    try:
        pf_by_scale = R.run_pf_lik_ensemble_scales(hw, tw, n_particles=n_particles, n_seeds=n_seeds)
        tvt_beam = R.run_beam_ensemble(hw, tw)
    except Exception as e:
        return None

    _, variant, _, _ = R.selector_well_code(hw)
    tvt_selector = R.apply_selector_variant(variant, pf_by_scale, tvt_beam, last_tvt, hw=hw, tw=tw)
    sel_ev = tvt_selector[ev_idx]

    out = {}
    out['P_persistence'] = (persist, truth)
    # A: selector only
    out['A_selector'] = (sel_ev, truth)
    # B: selector + projection (anchor = selector)
    projB = R.apply_projection(hw, ev_idx, sel_ev)
    out['B_sel_proj'] = (projB, truth)
    # B2: selector + GR datum-shift + projection
    if do_datum:
        sel_ds = gr_datum_shift(hw, tw, sel_ev.copy(), ev_idx)
        out['B2_sel_datum_proj'] = (R.apply_projection(hw, ev_idx, sel_ds), truth)
    # C: anchor with tree residual branch then projection
    if tree_resid_ev is not None:
        md_since = hw['MD'].values[ev_idx].astype(float) - float(kn['MD'].iloc[-1])
        pf_ancc = pf_by_scale['pf_scale_8'][ev_idx]  # PF as the pf-residual proxy
        pf_resid = pf_ancc - last_tvt
        dR = R.apply_pp(md_since, tree_resid_ev, pf_resid, R.RIDGE_PP_ALPHA, R.RIDGE_PP_TAU, R.RIDGE_PP_W_PF)
        sub1_ev = last_tvt + dR
        anchor = R.SP45_RIDGE_MODEL_WEIGHT * sub1_ev + R.SP45_SELECTOR_WEIGHT * sel_ev
        out['C_anchor_proj'] = (R.apply_projection(hw, ev_idx, anchor), truth)
    return (wd.well_id, out)


def pooled(pairs):
    sse = 0.0; n = 0
    for pred, truth in pairs:
        e = np.asarray(pred, float) - np.asarray(truth, float)
        sse += float(np.sum(e * e)); n += e.size
    return float(np.sqrt(sse / n)) if n else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_wells', type=int, default=40)
    ap.add_argument('--n_seeds', type=int, default=24)
    ap.add_argument('--n_particles', type=int, default=500)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--datum', action='store_true')
    ap.add_argument('--save', type=str, default='')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    root = data_root()
    print('data_root:', root, flush=True)
    t0 = time.time()
    ds = load_dataset(root, 'train')
    wids = sorted(ds.keys())
    print(f'loaded {len(wids)} wells in {time.time()-t0:.1f}s', flush=True)
    if args.n_wells > 0:
        rng = np.random.default_rng(args.seed)
        wids = list(rng.choice(wids, size=min(args.n_wells, len(wids)), replace=False))
    print(f'processing {len(wids)} wells | seeds={args.n_seeds} particles={args.n_particles}', flush=True)

    t0 = time.time()
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(process_well)(ds[w], args.n_seeds, args.n_particles, args.datum)
        for w in wids)
    results = [r for r in results if r is not None]
    dt = time.time() - t0
    print(f'processed {len(results)} wells in {dt:.1f}s ({dt/max(len(results),1):.2f}s/well)', flush=True)

    configs = {}
    for wid, out in results:
        for cfg, pair in out.items():
            configs.setdefault(cfg, []).append(pair)

    print('\n================ POOLED RMSE BY CONFIG ================', flush=True)
    for cfg in sorted(configs):
        print(f'  {cfg:24s} : {pooled(configs[cfg]):.4f}   (n_wells={len(configs[cfg])})', flush=True)
    print('======================================================', flush=True)

    if args.save:
        rows = []
        for wid, out in results:
            for cfg, (pred, truth) in out.items():
                rows.append((wid, cfg, np.asarray(pred, float), np.asarray(truth, float)))
        np.savez_compressed(args.save,
                            wids=np.array([r[0] for r in rows]),
                            cfgs=np.array([r[1] for r in rows]),
                            preds=np.array([r[2] for r in rows], dtype=object),
                            truths=np.array([r[3] for r in rows], dtype=object))
        print('saved predictions to', args.save, flush=True)


if __name__ == '__main__':
    main()
