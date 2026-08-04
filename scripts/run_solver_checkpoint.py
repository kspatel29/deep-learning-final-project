"""First-signal checkpoint for the classical GR-correlation DP solver.

Runs solve_well at the REAL PS over a subset of train wells (a mix of easy +
known-hard) and compares pooled + per-well RMSE against persistence and the
marker (spatial) prior. Leakage-safe: the marker surface is fit from all train
wells whose pad is NOT in the subset.

Run (PACE):
  ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data \
      python scripts/run_solver_checkpoint.py --n-random 30 --seed 0
"""
from __future__ import annotations
import argparse
import time
import numpy as np

from tvt.io import load_dataset, data_root
from tvt.cv import pad_id, eval_slice
from tvt.prior import fit_marker_surface
from tvt.baselines import persistence_predict, marker_prior_predict
from tvt.solver import solve_well, SolverConfig
from tvt.metric import pooled_rmse, rmse_report

# worst-10 persistence wells (id: persistence RMSE) from the task brief
WORST10 = ["1b1eba53", "86454a6f", "a959858c", "2fd68f7b", "5f4d2a52",
           "f88ddb26", "ba48188d", "389ae58f", "f6d009f4", "43e16325"]


def _rmse(pred, truth):
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(truth)) ** 2)))


def main(n_random=30, seed=0, wells_override=None):
    rng = np.random.default_rng(seed)
    wells = load_dataset(data_root(), "train")
    all_ids = sorted(wells.keys())

    if wells_override:
        subset = [w for w in wells_override if w in wells]
        hard = [w for w in subset if w in WORST10]
    else:
        hard = [w for w in WORST10 if w in wells]
        pool = [w for w in all_ids if w not in hard]
        rng.shuffle(pool)
        subset = hard + pool[:n_random]
    subset_pads = {pad_id(wells[w]) for w in subset}

    # leakage-safe marker surface: exclude every subset pad, single GP fit.
    train_for_surface = {w: wd for w, wd in wells.items()
                         if pad_id(wd) not in subset_pads}
    t0 = time.time()
    surface = fit_marker_surface(train_for_surface, exclude_pad=None,
                                 marker="ANCC", cell_ft=100.0, max_points=1000,
                                 rng=np.random.default_rng(seed))
    print(f"[surface] fit on {len(train_for_surface)} wells "
          f"(excluded {len(subset_pads)} subset pads) in {time.time()-t0:.1f}s")

    cfg_value = SolverConfig(band_ft=40.0, bin_ft=0.5, ncc_weight=0.0,
                             n_slopes=1, prior_penalty=0.05)
    cfg_full = SolverConfig(band_ft=40.0, bin_ft=0.5, ncc_weight=0.5,
                            scales=(20.0, 40.0), n_slopes=2, prior_penalty=0.05)

    truth, pers, prio, sval, sful = {}, {}, {}, {}, {}
    per_well = []
    for w in subset:
        wd = wells[w]
        ps = wd.ps_index
        idx = eval_slice(wd.n_rows, ps)
        tr = wd.tvt_true[idx]
        truth[w] = tr
        pers[w] = persistence_predict(wd, ps)
        prio[w] = marker_prior_predict(wd, ps, surface)

        t1 = time.time()
        sval[w] = solve_well(wd, ps, surface, cfg_value)["pred"]
        tval = time.time() - t1
        t2 = time.time()
        sful[w] = solve_well(wd, ps, surface, cfg_full)["pred"]
        tful = time.time() - t2

        per_well.append((w, len(idx), _rmse(pers[w], tr), _rmse(prio[w], tr),
                         _rmse(sval[w], tr), _rmse(sful[w], tr), tval, tful,
                         w in hard))

    # ---- pooled + distribution report ----
    print("\n==== POOLED RMSE over subset (%d wells) ====" % len(subset))
    for name, d in [("persistence", pers), ("marker_prior", prio),
                    ("solver_value", sval), ("solver_full", sful)]:
        r = rmse_report(d, truth)
        print(f"  {name:14s} pooled={r['pooled']:7.3f}  median={r['median']:6.2f}"
              f"  p90={r['p90']:6.2f}  max={r['max']:7.2f}  n_cat(>15)={r['n_catastrophic']}")

    # ---- per-well table ----
    print("\n==== PER-WELL RMSE (persist / marker / solver_value / solver_full) ====")
    print(f"{'well':10s} {'rows':>5s} {'persist':>8s} {'marker':>8s} "
          f"{'s_value':>8s} {'s_full':>8s} {'t_val':>6s} {'t_full':>6s}  hard")
    for (w, n, rp, rm, rv, rf, tv, tf, ish) in sorted(per_well, key=lambda z: -z[2]):
        print(f"{w:10s} {n:5d} {rp:8.2f} {rm:8.2f} {rv:8.2f} {rf:8.2f} "
              f"{tv:6.1f} {tf:6.1f}  {'*' if ish else ''}")

    # ---- hard-well focus ----
    print("\n==== HARD WELLS (worst-10 persistence) ====")
    for (w, n, rp, rm, rv, rf, tv, tf, ish) in per_well:
        if ish:
            print(f"  {w}: persist={rp:.1f}  marker={rm:.1f}  "
                  f"solver_value={rv:.1f}  solver_full={rf:.1f}")

    tvals = [z[6] for z in per_well]
    tfuls = [z[7] for z in per_well]
    print(f"\n[timing] solver_value {np.mean(tvals):.1f}s/well  "
          f"solver_full {np.mean(tfuls):.1f}s/well  "
          f"(median rows {int(np.median([z[1] for z in per_well]))})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-random", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wells", type=str, default=None,
                    help="comma-separated well ids to override the subset")
    a = ap.parse_args()
    wo = a.wells.split(",") if a.wells else None
    main(a.n_random, a.seed, wo)
