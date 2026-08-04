"""Parallel solver evaluation harness (iteration engine).

Two modes:
  --subset N   : fixed iteration subset = worst-10 persistence wells + N random
                 (seeded). One leakage-safe marker surface fit excluding every
                 subset pad. Fast; use for config iteration.
  --full       : honest full-773 eval with pad-grouped CV. For each fold, fit a
                 marker surface on the train pads and predict the held-out val
                 wells. Every well is scored exactly once, out-of-fold.

Solver configs to evaluate live in CONFIGS below; edit and re-run. Persistence
and marker_prior are always reported as references.

Runs wells in parallel with multiprocessing.Pool (wells are independent). The
marker surface + well dict are shared to workers via a module global set in the
pool initializer (avoids re-pickling the GP per task).

Run (PACE):
  ROGII_DATA_ROOT=$DATA python scripts/eval_solver.py --subset 70 --procs 16
  ROGII_DATA_ROOT=$DATA python scripts/eval_solver.py --full --procs 32
"""
from __future__ import annotations
import argparse
import time
import numpy as np

from tvt.io import load_dataset, data_root
from tvt.cv import pad_id, eval_slice, group_kfold_splits
from tvt.prior import fit_marker_surface
from tvt.baselines import persistence_predict, marker_prior_predict
from tvt.solver import solve_well, SolverConfig
from tvt.metric import pooled_rmse, per_well_rmse

WORST10 = ["1b1eba53", "86454a6f", "a959858c", "2fd68f7b", "5f4d2a52",
           "f88ddb26", "ba48188d", "389ae58f", "f6d009f4", "43e16325"]

# ---- configs under evaluation (edit here to iterate) -----------------------
CONFIGS: dict[str, SolverConfig] = {
    "value": SolverConfig(band_ft=40.0, bin_ft=0.5, ncc_weight=0.0,
                          n_slopes=1, prior_penalty=0.05),
    "full": SolverConfig(band_ft=40.0, bin_ft=0.5, ncc_weight=0.5,
                         scales=(20.0, 40.0), n_slopes=2, prior_penalty=0.05),
}

# module globals for workers
_WELLS = None
_SURFACE = None


def _init(wells, surface):
    global _WELLS, _SURFACE
    _WELLS = wells
    _SURFACE = surface


def _work(args):
    """Run persistence, marker_prior, and every CONFIG for one well."""
    wid, surface_key = args
    wd = _WELLS[wid]
    surface = _SURFACE if not isinstance(_SURFACE, dict) else _SURFACE[surface_key]
    ps = wd.ps_index
    idx = eval_slice(wd.n_rows, ps)
    out = {"truth": wd.tvt_true[idx],
           "persistence": persistence_predict(wd, ps),
           "marker_prior": marker_prior_predict(wd, ps, surface)}
    for name, cfg in CONFIGS.items():
        out[name] = solve_well(wd, ps, surface, cfg)["pred"]
    return wid, out


def _rmse(pred, truth):
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(truth)) ** 2)))


def _report(results, hard_set):
    """results: {wid: {name: array}}. Print pooled + distribution + head/tail."""
    truth = {w: results[w]["truth"] for w in results}
    names = ["persistence", "marker_prior"] + list(CONFIGS.keys())
    print("\n==== POOLED RMSE (%d wells; %d hard) ====" % (len(results), len(hard_set)))
    hard = [w for w in results if w in hard_set]
    easy = [w for w in results if w not in hard_set]
    for name in names:
        preds = {w: results[w][name] for w in results}
        pw = per_well_rmse(preds, truth)
        vals = np.array(list(pw.values()))
        pooled = pooled_rmse(preds, truth)
        # head (easy) vs tail (hard) pooled
        ph = pooled_rmse({w: preds[w] for w in hard}, {w: truth[w] for w in hard}) if hard else float("nan")
        pe = pooled_rmse({w: preds[w] for w in easy}, {w: truth[w] for w in easy}) if easy else float("nan")
        print(f"  {name:14s} pooled={pooled:7.3f}  median={np.median(vals):6.2f}"
              f"  p90={np.percentile(vals,90):6.2f}  p95={np.percentile(vals,95):6.2f}"
              f"  max={vals.max():7.2f}  n_cat(>15)={int((vals>15).sum()):3d}"
              f"  | hard_pool={ph:6.2f} easy_pool={pe:6.2f}")

    # per-config: how many wells did it improve vs marker_prior, and net effect
    mp = {w: results[w]["marker_prior"] for w in results}
    mp_pw = per_well_rmse(mp, truth)
    print("\n==== vs marker_prior (per-well) ====")
    for name in CONFIGS:
        pw = per_well_rmse({w: results[w][name] for w in results}, truth)
        deltas = np.array([pw[w] - mp_pw[w] for w in results])
        helped = int((deltas < -0.1).sum())
        hurt = int((deltas > 0.1).sum())
        print(f"  {name:10s}  helped={helped:3d}  hurt={hurt:3d}  "
              f"mean_delta={deltas.mean():+.3f}  worst_hurt={deltas.max():+.2f}  "
              f"best_help={deltas.min():+.2f}")


def run_subset(wells, n_random, seed, procs):
    all_ids = sorted(wells.keys())
    hard = [w for w in WORST10 if w in wells]
    rng = np.random.default_rng(seed)
    pool_ids = [w for w in all_ids if w not in hard]
    rng.shuffle(pool_ids)
    subset = hard + pool_ids[:n_random]
    subset_pads = {pad_id(wells[w]) for w in subset}
    train_for_surface = {w: wd for w, wd in wells.items()
                         if pad_id(wd) not in subset_pads}
    t0 = time.time()
    surface = fit_marker_surface(train_for_surface, exclude_pad=None,
                                 marker="ANCC", cell_ft=100.0, max_points=1000,
                                 rng=np.random.default_rng(seed))
    print(f"[surface] fit on {len(train_for_surface)} wells "
          f"(excluded {len(subset_pads)} subset pads) in {time.time()-t0:.1f}s")

    import multiprocessing as mp
    sub_wells = {w: wells[w] for w in subset}
    t1 = time.time()
    with mp.Pool(procs, initializer=_init, initargs=(sub_wells, surface)) as p:
        res = dict(p.map(_work, [(w, None) for w in subset]))
    print(f"[solve] {len(subset)} wells in {time.time()-t1:.1f}s on {procs} procs")
    _report(res, set(hard))


def run_full(wells, n_folds, seed, procs):
    import multiprocessing as mp
    rng = np.random.default_rng(seed)
    folds = group_kfold_splits(wells, n_splits=n_folds, rng=rng)
    results = {}
    t_all = time.time()
    for fi, (tr_ids, va_ids) in enumerate(folds):
        train_sub = {w: wells[w] for w in tr_ids}
        t0 = time.time()
        surface = fit_marker_surface(train_sub, exclude_pad=None, marker="ANCC",
                                     cell_ft=100.0, max_points=1500,
                                     rng=np.random.default_rng(seed + fi))
        va_wells = {w: wells[w] for w in va_ids}
        with mp.Pool(procs, initializer=_init, initargs=(va_wells, surface)) as p:
            r = dict(p.map(_work, [(w, None) for w in va_ids]))
        results.update(r)
        print(f"[fold {fi}] {len(va_ids)} val wells, surface on {len(tr_ids)} "
              f"in {time.time()-t0:.1f}s (cum {time.time()-t_all:.0f}s)")
    _report(results, set(w for w in WORST10 if w in results))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=None,
                    help="n_random extra wells (subset mode)")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    wells = load_dataset(data_root(), "train")
    if a.full:
        run_full(wells, a.folds, a.seed, a.procs)
    else:
        run_subset(wells, a.subset if a.subset is not None else 70, a.seed, a.procs)


if __name__ == "__main__":
    main()
