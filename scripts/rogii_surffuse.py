#!/usr/bin/env python
"""TASK 2: fuse the neighbour-kriged marker SURFACE into the PF as an extra
observation term, so the PF's OWN likelihood-weighted mean improves.

WHY (from Task 1): pooled RMSE is L2 => minimised by the posterior MEAN, not the
MODE. Every post-hoc RANKER failed (18-60). But an s_surf-weighted MEAN over the
candidate pool beat the incumbent out-of-sample (9.62 vs 10.14), and beat a
matched no-information ensembling control (9.88). So the surface carries real
information usable as a WEIGHT. The principled home for a weight is the PF's own
likelihood -- reweighting particles ONLINE -- not a post-hoc pick.

INTEGRITY: surf_u comes from a marker surface kriged from OTHER wells only
(leave-one-well-out + --exclude_radius). The per-well datum constant c is taken
from the well's OWN VISIBLE HEEL (TVT_input, given at inference). The target
well's own markers/TVT are NEVER read. Truth is used ONLY for final scoring.
"""
from __future__ import annotations
import os, sys, time, argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R
from rogii_dipprior import MarkerSurface

ALPHAS = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
TAIL_WELLS = ['5f4d2a52', '81bf5923', '4caa7289', 'ab112491', 'bb682ebd',
              '11d0f5ac', '8612b37f', 'd924e971', '05a0ee4d']


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def process_well(wd, surface, args):
    hw = wd.features.copy().reset_index(drop=True)
    tw = wd.typewell.copy()
    tvt_in = hw['TVT_input'].to_numpy(float)
    ev_idx = np.flatnonzero(~np.isfinite(tvt_in))
    kn_idx = np.flatnonzero(np.isfinite(tvt_in))
    if len(ev_idx) == 0 or wd.tvt_true is None or len(kn_idx) < 10:
        return None
    X = hw['X'].to_numpy(float); Y = hw['Y'].to_numpy(float); Z = hw['Z'].to_numpy(float)
    ps = int(kn_idx[-1])
    last_tvt = float(tvt_in[ps])
    truth = np.asarray(wd.tvt_true, float)[ev_idx]

    # ---- surface -> predicted U along the KNOWN trajectory -----------------
    wc = surface.wcode[wd.well_id]
    top = surface.predict(X[ev_idx], Y[ev_idx], wc, exclude_radius=args.exclude_radius)
    ps_top = surface.predict(np.array([X[ps]]), np.array([Y[ps]]), wc,
                             exclude_radius=args.exclude_radius)[0]
    surf_u = None
    if np.isfinite(ps_top) and np.isfinite(top).mean() > 0.5:
        # datum constant from the well's OWN visible heel (legal at inference)
        c = last_tvt - (ps_top - Z[ps])
        u = top + c                      # U_surf = TVT_surf + Z = top + c
        if not np.isfinite(u).all():
            g = np.isfinite(u)
            u = np.interp(np.arange(len(u)), np.flatnonzero(g), u[g])
        surf_u = u

    # ---- pipeline pieces that do NOT depend on the PF ----------------------
    tvt_beam = R.run_beam_ensemble(hw, tw)
    _, variant, _, _ = R.selector_well_code(hw)

    def incumbent_for(alpha):
        kw = {}
        if surf_u is not None and alpha > 0:
            kw = dict(surf_u=surf_u, surf_alpha=float(alpha), surf_sigma=args.surf_sigma)
        pred_arr, liks = R.run_pf_seeds(hw, tw, n_particles=args.n_particles,
                                        n_seeds=args.n_seeds, **kw)
        pf_by_scale = R.blend_pf_seeds(pred_arr, liks)
        full = R.apply_selector_variant(variant, pf_by_scale, tvt_beam, last_tvt, hw=hw, tw=tw)
        return np.asarray(R.apply_projection(hw, ev_idx, np.asarray(full, float)[ev_idx]), float)

    out = dict(wid=wd.well_id, n_ev=int(len(ev_idx)), has_surf=surf_u is not None,
               surf_rmse=(_rmse(surf_u - Z[ev_idx], truth) if surf_u is not None else np.nan))
    for a in args.alphas:
        p = incumbent_for(a)
        out['sse_%g' % a] = float(np.sum((p - truth) ** 2))
        out['rmse_%g' % a] = _rmse(p, truth)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_wells', type=int, default=28)
    ap.add_argument('--n_seeds', type=int, default=128)
    ap.add_argument('--n_particles', type=int, default=500)
    ap.add_argument('--marker', default='ASTNU')
    ap.add_argument('--exclude_radius', type=float, default=500.0)
    ap.add_argument('--surf_sigma', type=float, default=20.0)
    ap.add_argument('--alphas', default=','.join(str(a) for a in ALPHAS))
    ap.add_argument('--jobs', type=int, default=24)
    ap.add_argument('--npz', default='/home/hice1/kpatel3009/scratch/rogii/repro/multimodal_candidates.npz')
    ap.add_argument('--out_json', default='')
    args = ap.parse_args()
    args.alphas = [float(x) for x in args.alphas.split(',')]

    t0 = time.time()
    wells = load_dataset(data_root(), 'train')
    wells = {w: d for w, d in wells.items() if d.tvt_true is not None and d.tops is not None}
    print('[load] %d wells %.0fs' % (len(wells), time.time() - t0), flush=True)
    surface = MarkerSurface(wells, marker=args.marker)
    print('[surface] %d bins marker=%s r_excl=%g %.0fs'
          % (len(surface.bx), args.marker, args.exclude_radius, time.time() - t0), flush=True)

    # control: saved incumbent per-well RMSE (the 10.1420 pool)
    z = np.load(args.npz, allow_pickle=True)
    base = {w: float(np.asarray(z['rmse'][i], float)[0]) for i, w in enumerate(z['wids'])}
    del z

    wids = [w for w in TAIL_WELLS if w in wells]
    for w in sorted(wells):
        if len(wids) >= args.n_wells:
            break
        if w not in wids:
            wids.append(w)
    print('[run] %d wells jobs=%d alphas=%s' % (len(wids), args.jobs, args.alphas), flush=True)

    from joblib import Parallel, delayed

    def one(wid):
        t = time.time()
        try:
            r = process_well(wells[wid], surface, args)
        except Exception as e:
            import traceback
            print('[ERR] %s %r\n%s' % (wid, e, traceback.format_exc()), flush=True)
            return None
        if r is not None:
            r['base'] = base.get(wid, np.nan)
            print('[well] %-10s base=%7.3f  a0=%7.3f  %s  surf=%6.1f  %.0fs'
                  % (wid, r['base'], r['rmse_0'],
                     ' '.join('a%g=%7.3f' % (a, r['rmse_%g' % a]) for a in args.alphas if a > 0),
                     r['surf_rmse'], time.time() - t), flush=True)
        return r

    res = [r for r in Parallel(n_jobs=args.jobs, backend='loky')(delayed(one)(w) for w in wids)
           if r is not None]

    # ---- GATE: alpha=0 must reproduce the saved incumbent bit-for-bit ------
    d = np.array([abs(r['rmse_0'] - r['base']) for r in res if np.isfinite(r['base'])])
    print('\n=== GATE: alpha=0 vs saved incumbent (bit-exactness of the patch) ===')
    print('   n=%d  max|drmse|=%.2e  %s' % (len(d), d.max(),
          'OK - patch is inert at defaults' if d.max() < 1e-6 else '*** PATCH CHANGED DEFAULT BEHAVIOUR ***'))

    n = sum(r['n_ev'] for r in res)
    print('\n=== SURFACE-FUSED PF: pooled RMSE on %d smoke wells (%d rows) ===' % (len(res), n))
    print('   surf_sigma=%g  exclude_radius=%g  n_seeds=%d' % (args.surf_sigma, args.exclude_radius, args.n_seeds))
    print('   %-10s %10s %10s' % ('alpha', 'pooled', 'vs a=0'))
    p0 = None
    for a in args.alphas:
        p = float(np.sqrt(sum(r['sse_%g' % a] for r in res) / n))
        if p0 is None:
            p0 = p
        print('   %-10g %10.4f %+10.4f' % (a, p, p - p0), flush=True)
    ns = sum(1 for r in res if not r['has_surf'])
    print('   wells with NO surface (fall back to plain PF): %d/%d' % (ns, len(res)))
    print('\n[total] %.0fs  (%.1fs/well/alpha)'
          % (time.time() - t0, (time.time() - t0) / max(1, len(res) * len(args.alphas))))

    if args.out_json:
        import json
        json.dump([{k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                    for k, v in r.items()} for r in res], open(args.out_json, 'w'), indent=1)
        print('wrote ' + args.out_json)


if __name__ == '__main__':
    main()
