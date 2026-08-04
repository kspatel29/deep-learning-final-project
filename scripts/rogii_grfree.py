#!/usr/bin/env python
"""GR-FREE structure-only TVT family (per-row, full-773 OOF).

The decorrelated family: predict the suffix TVT using ONLY neighbour
formation-surface geometry + the well's own (given) X/Y/Z/MD path + the
observed heel TVT_input.  NO gamma-ray emission at all -> structurally
cannot branch-flip, so its errors should land on DIFFERENT wells than the
whole GR-matching-PF family (base / dip / T^L).

Recipe (identical algebra to rogii_dipprior.tvt_surf, no PF):
    marker surface U(X,Y) = TVT + Z  kriged from OTHER wells (leave-one-WELL-out
    + exclude_radius r, self-excluding).  Predict
        TVT(MD) = U_hat(X(MD),Y(MD)) - Z(MD) + c
    with the single constant c pinned at the observed PS so the prediction
    matches TVT_input at the last known station:
        c = TVT_input(PS) - (U_hat(X_ps,Y_ps) - Z_ps).

Variants dumped per row:
  grfree_surf : absolute kriged ASTNU surface (primary).
  grfree_med  : per-row median over all 6 marker surfaces (robust).
  grfree_line : PS-anchored STRAIGHT dip line, slope = surface gradient r_hat
                (single slope -> cannot blow up on one bad kriged bin).

LEAKAGE: the target well's own markers / own TVT are NEVER used (MarkerSurface
is leave-one-well-out + exclude_radius).  Truth enters only in the saved npz for
downstream scoring.  Row id = '<wid>_<ev_index>' -> aligns with the dip / T^L OOF.
"""
from __future__ import annotations
import os, sys, time, argparse
import numpy as np

sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
from tvt.io import load_dataset, data_root
from tvt.whitelist import MARKER_COLUMNS
from rogii_dipprior import MarkerSurface, _rmse

TAIL_THRESH = 15.0


def _fill(t):
    t = np.asarray(t, float)
    g = np.isfinite(t)
    if not g.any():
        return None
    if g.all():
        return t
    return np.interp(np.arange(len(t)), np.flatnonzero(g), t[g])


def process_well(wd, surfaces, R_excl, n_query):
    hw = wd.features
    tvt_in = hw['TVT_input'].to_numpy(float)
    ev_idx = np.flatnonzero(~np.isfinite(tvt_in))
    kn_idx = np.flatnonzero(np.isfinite(tvt_in))
    if len(ev_idx) < 50 or len(kn_idx) < 10 or wd.tvt_true is None:
        return None
    X = hw['X'].to_numpy(float); Y = hw['Y'].to_numpy(float)
    Z = hw['Z'].to_numpy(float); MD = hw['MD'].to_numpy(float)
    truth = np.asarray(wd.tvt_true, float)[ev_idx]
    ps = int(kn_idx[-1]); last_tvt = float(tvt_in[ps])
    wc = surfaces['ASTNU'].wcode[wd.well_id]

    # ---- absolute surface per marker -------------------------------------
    per_marker = []
    surf_astnu = None
    for m in MARKER_COLUMNS:
        surf = surfaces[m]
        top = surf.predict(X[ev_idx], Y[ev_idx], wc, exclude_radius=R_excl)
        ps_top = surf.predict(np.array([X[ps]]), np.array([Y[ps]]), wc,
                              exclude_radius=R_excl)[0]
        if not np.isfinite(ps_top) or np.isfinite(top).mean() <= 0.5:
            per_marker.append(np.full(len(ev_idx), np.nan))
            continue
        c = last_tvt - (ps_top - Z[ps])
        t = _fill(top - Z[ev_idx] + c)
        if t is None:
            per_marker.append(np.full(len(ev_idx), np.nan))
            continue
        per_marker.append(t)
        if m == 'ASTNU':
            surf_astnu = t
    stack = np.vstack(per_marker)
    with np.errstate(all='ignore'):
        med = np.nanmedian(stack, axis=0)
    med = _fill(med)
    if surf_astnu is None:
        surf_astnu = med if med is not None else np.full(len(ev_idx), np.nan)
    if med is None:
        med = surf_astnu

    # ---- straight dip line: single slope r_hat (surface gradient) ---------
    qi = np.unique(np.concatenate(
        [[ps], ev_idx[np.linspace(0, len(ev_idx) - 1, n_query).astype(int)]]))
    sv = surfaces['ASTNU'].predict(X[qi], Y[qi], wc, exclude_radius=R_excl)
    ok = np.isfinite(sv)
    if ok.sum() >= 2:
        mdq = MD[qi][ok]; svq = sv[ok]
        r_hat = float((svq[-1] - svq[0]) / max(mdq[-1] - mdq[0], 1.0))
    else:
        r_hat = 0.0
    line = last_tvt + r_hat * (MD[ev_idx] - MD[ps]) - (Z[ev_idx] - Z[ps])

    ids = np.array(['%s_%d' % (wd.well_id, int(i)) for i in ev_idx])
    return dict(
        wid=wd.well_id, ids=ids, truth=truth,
        surf=np.asarray(surf_astnu, float), med=np.asarray(med, float),
        line=np.asarray(line, float),
        rmse_surf=_rmse(surf_astnu, truth), rmse_med=_rmse(med, truth),
        rmse_line=_rmse(line, truth),
        sse_surf=float(np.sum((surf_astnu - truth) ** 2)),
        sse_med=float(np.sum((med - truth) ** 2)),
        sse_line=float(np.sum((line - truth) ** 2)),
        n_ev=len(ev_idx),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_wells', type=int, default=0)
    ap.add_argument('--exclude_radius', type=float, default=1000.0)
    ap.add_argument('--n_query', type=int, default=25)
    ap.add_argument('--jobs', type=int, default=28)
    ap.add_argument('--out_npz', default='')
    args = ap.parse_args()

    t0 = time.time()
    wells = load_dataset(data_root(), 'train')
    wells = {w: d for w, d in wells.items()
             if d.tvt_true is not None and d.tops is not None}
    print('[load] %d wells  %.0fs' % (len(wells), time.time() - t0), flush=True)
    surfaces = {m: MarkerSurface(wells, marker=m) for m in MARKER_COLUMNS}
    print('[surface] built %d marker surfaces  %.0fs'
          % (len(surfaces), time.time() - t0), flush=True)

    wids = sorted(wells)
    if args.n_wells:
        wids = wids[:args.n_wells]
    print('[run] %d wells  jobs=%d  excl_r=%g' % (len(wids), args.jobs, args.exclude_radius), flush=True)

    from joblib import Parallel, delayed

    def one(wid):
        t = time.time()
        try:
            r = process_well(wells[wid], surfaces, args.exclude_radius, args.n_query)
        except Exception:
            import traceback
            print('[ERR] %s %s' % (wid, traceback.format_exc()), flush=True)
            return None
        if r is not None:
            print('[well] %-10s n=%5d surf=%7.3f med=%7.3f line=%7.3f  %.0fs'
                  % (wid, r['n_ev'], r['rmse_surf'], r['rmse_med'], r['rmse_line'],
                     time.time() - t), flush=True)
        return r

    res = [r for r in Parallel(n_jobs=args.jobs, backend='loky')(delayed(one)(w) for w in wids)
           if r is not None]

    n = sum(r['n_ev'] for r in res)
    def pooled(k):
        return float(np.sqrt(sum(r['sse_' + k] for r in res) / n))
    print('\n' + '=' * 70)
    print('GR-FREE  n_wells=%d  n_rows=%d  excl_r=%g' % (len(res), n, args.exclude_radius))
    for k in ('surf', 'med', 'line'):
        pw = np.array([r['rmse_' + k] for r in res])
        print('  %-6s pooled %8.4f   per-well mean %7.3f median %7.3f   #>15 %d'
              % (k, pooled(k), pw.mean(), np.median(pw), int((pw > TAIL_THRESH).sum())))
    print('=' * 70, flush=True)

    if args.out_npz:
        ids = np.concatenate([r['ids'] for r in res])
        well = np.concatenate([[r['wid']] * r['n_ev'] for r in res])
        out = dict(id=ids.astype(str), well=well.astype(str),
                   truth=np.concatenate([r['truth'] for r in res]),
                   grfree_surf=np.concatenate([r['surf'] for r in res]),
                   grfree_med=np.concatenate([r['med'] for r in res]),
                   grfree_line=np.concatenate([r['line'] for r in res]))
        np.savez_compressed(os.path.expanduser(args.out_npz), **out)
        print('wrote npz %s (%d rows)' % (args.out_npz, len(ids)), flush=True)
    print('[total] %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
