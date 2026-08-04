"""Milestone-1/2 honest baselines at the real PS, pad-grouped CV.
Run: python scripts/run_baselines.py            (persistence + marker prior)
     python scripts/run_baselines.py --old-prior (also the raw-TVT prior; slow)

Stages
------
persistence   : last known TVT_input carried forward (competition floor).
marker_prior  : CORRECTED spatial prior. Krige the offset-well marker-elevation
                surface top(X,Y) from ALL OTHER wells' tops, then
                TVT_pred = top(X,Y) - Z + c, with c calibrated at the PS point.
spatial_prior : OLD prior (raw absolute TVT kriged); off by default (~106 ft).

Data root comes from env ROGII_DATA_ROOT (on PACE: ~/scratch/rogii/data).

Note (deviation from the M1 plan): the plan refit a leave-one-pad-out surface per
validation well. GroupKFold guarantees no training well shares a validation pad,
so that per-well fit is on exactly `train_sub` for every val well in the fold ->
we fit ONCE per fold and reuse it. Mathematically the same leave-one-pad-out
estimate (identical training set; only the random point subsample differs) and
turns 773 GP fits into `n_folds`. max_points/n_restarts reduced for tractability.
"""
from __future__ import annotations
import argparse
import numpy as np
from tvt.io import load_dataset, data_root
from tvt.cv import group_kfold_splits, eval_slice
from tvt.baselines import persistence_predict, prior_predict, marker_prior_predict
from tvt.prior import fit_spatial_prior, fit_marker_surface
from tvt.metric import rmse_report, per_well_rmse
from tvt.report import run_stage_report


def main(n_folds=5, max_val_wells=None, max_points=3000, n_restarts=0,
         cell_ft=100.0, marker="ANCC", old_prior=False, verbose=True):
    import time
    rng = np.random.default_rng(0)
    root = data_root()
    wells = load_dataset(root, "train")
    if verbose:
        print(f"loaded {len(wells)} train wells from {root}", flush=True)

    truth, pers, marker_pred, old_pred = {}, {}, {}, {}
    t0 = time.time()
    for fold, (tr_ids, va_ids) in enumerate(group_kfold_splits(wells, n_splits=n_folds, rng=rng)):
        train_sub = {w: wells[w] for w in tr_ids}
        surface = fit_marker_surface(train_sub, exclude_pad=None, marker=marker,
                                     cell_ft=cell_ft, max_points=max_points,
                                     rng=rng, n_restarts=n_restarts)
        old = (fit_spatial_prior(train_sub, exclude_pad=None, cell_ft=cell_ft,
                                 max_points=max_points, rng=rng, n_restarts=n_restarts)
               if old_prior else None)
        va_list = va_ids if max_val_wells is None else va_ids[:max_val_wells]
        for w in va_list:
            wd = wells[w]; ps = wd.ps_index
            idx = eval_slice(wd.n_rows, ps)
            truth[w] = wd.tvt_true[idx]
            pers[w] = persistence_predict(wd, ps)
            marker_pred[w] = marker_prior_predict(wd, ps, surface)
            if old is not None:
                old_pred[w] = prior_predict(wd, ps, old)
        if verbose:
            print(f"fold {fold}: {len(train_sub)} train / {len(va_list)} val "
                  f"scored  [{time.time()-t0:.1f}s]", flush=True)

    stages = {"persistence": pers, "marker_prior": marker_pred}
    if old_prior:
        stages["spatial_prior_old"] = old_pred
    df = run_stage_report(stages, truth)
    print("\n=== pooled + per-well RMSE (ft), real PS, pad-grouped CV ===")
    print(df.round(3).to_string())

    # head-to-head tail detail
    print("\n=== per-well RMSE distribution ===")
    for name, preds in stages.items():
        r = rmse_report(preds, truth)
        print(f"{name:20s} pooled={r['pooled']:7.3f}  median={r['median']:6.3f}  "
              f"p90={r['p90']:6.3f}  p95={r['p95']:6.3f}  max={r['max']:7.3f}  "
              f"n_catastrophic(>15ft)={r['n_catastrophic']:3d}/{r['n_wells']}")

    # win/loss vs persistence, per well
    pw_pers = per_well_rmse(pers, truth)
    pw_mark = per_well_rmse(marker_pred, truth)
    diffs = np.array([pw_mark[w] - pw_pers[w] for w in truth])
    print(f"\nmarker_prior vs persistence per-well: "
          f"better on {int((diffs < 0).sum())}/{len(diffs)} wells, "
          f"mean delta={diffs.mean():+.3f} ft (negative = marker better)")
    worst = sorted(truth, key=lambda w: pw_pers[w], reverse=True)[:10]
    print("worst-10 persistence wells (persistence -> marker RMSE ft):")
    for w in worst:
        print(f"  {w}: {pw_pers[w]:8.2f} -> {pw_mark[w]:8.2f}")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--max-val-wells", type=int, default=None)
    p.add_argument("--max-points", type=int, default=3000)
    p.add_argument("--n-restarts", type=int, default=0)
    p.add_argument("--cell-ft", type=float, default=100.0)
    p.add_argument("--marker", type=str, default="ANCC")
    p.add_argument("--old-prior", action="store_true", help="also run the raw-TVT prior")
    a = p.parse_args()
    main(n_folds=a.n_folds, max_val_wells=a.max_val_wells, max_points=a.max_points,
         n_restarts=a.n_restarts, cell_ft=a.cell_ft, marker=a.marker, old_prior=a.old_prior)
