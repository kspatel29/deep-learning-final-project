"""Evaluate the subsequence-DTW GR-alignment TVT predictor (tops-free).

DTW is fully per-well (no cross-well training), so the honest number is every
well scored once at its real PS. Persistence is the reference (~15.9); DL is
13.3 (reported elsewhere). Reports pooled RMSE, hard-well pooled, and the
correlation of predicted TVT with truth.

Run (PACE):
  ROGII_DATA_ROOT=$DATA python scripts/eval_dtw.py --subset 27 --procs 8
  ROGII_DATA_ROOT=$DATA python scripts/eval_dtw.py --full --procs 24
"""
from __future__ import annotations
import argparse, time
import numpy as np

from tvt.io import load_dataset, data_root
from tvt.cv import eval_slice
from tvt.baselines import persistence_predict
from tvt.dtw_align import DTWConfig, dtw_global, dtw_window
from tvt.metric import pooled_rmse, per_well_rmse

HARD = ["1b1eba53", "86454a6f", "a959858c", "2fd68f7b", "5f4d2a52",
        "f88ddb26", "ba48188d", "389ae58f", "f6d009f4", "43e16325"]

# configs to evaluate (edit to tune)
CONFIGS: dict[str, tuple[str, DTWConfig]] = {
    "glob": ("global", DTWConfig(band_ft=80.0, max_adv=3, prior_penalty=0.02,
                                 start_penalty=0.5, baseline="persistence")),
    "win":  ("window", DTWConfig(band_ft=80.0, prior_penalty=0.03, win_ft=150.0,
                                 stride_ft=8.0, cand_step_ft=1.0, sakoe_band=8,
                                 baseline="persistence")),
}

_WELLS = None


def _init(wells):
    global _WELLS
    _WELLS = wells


def _work(wid):
    wd = _WELLS[wid]
    ps = wd.ps_index
    idx = eval_slice(wd.n_rows, ps)
    out = {"truth": wd.tvt_true[idx], "persistence": persistence_predict(wd, ps)}
    conf = {}
    for name, (kind, cfg) in CONFIGS.items():
        if kind == "global":
            p, c = dtw_global(wd, ps, cfg)
        else:
            p, c = dtw_window(wd, ps, cfg)
        out[name] = p
        conf[name] = float(np.nanmean(c)) if c.size else 0.0
    return wid, out, conf


def _corr(pred, truth):
    p = np.asarray(pred, float); t = np.asarray(truth, float)
    m = np.isfinite(p) & np.isfinite(t)
    if m.sum() < 3 or np.std(p[m]) < 1e-9 or np.std(t[m]) < 1e-9:
        return np.nan
    return float(np.corrcoef(p[m], t[m])[0, 1])


def _report(results, hard_set):
    truth = {w: results[w]["truth"] for w in results}
    names = ["persistence"] + list(CONFIGS.keys())
    hard = [w for w in results if w in hard_set]
    easy = [w for w in results if w not in hard_set]
    print("\n==== POOLED RMSE (%d wells; %d hard) ====" % (len(results), len(hard)))
    for name in names:
        preds = {w: results[w][name] for w in results}
        pw = per_well_rmse(preds, truth)
        vals = np.array(list(pw.values()))
        pooled = pooled_rmse(preds, truth)
        ph = pooled_rmse({w: preds[w] for w in hard}, {w: truth[w] for w in hard}) if hard else float("nan")
        pe = pooled_rmse({w: preds[w] for w in easy}, {w: truth[w] for w in easy}) if easy else float("nan")
        # correlation of pred vs truth (per-well, then median) and of excursions
        cor = np.array([_corr(preds[w], truth[w]) for w in results])
        # excursion correlation: pred-ps vs truth-ps
        cor_x = []
        for w in results:
            ps_val = truth[w][0]  # eval row0 ~ PS
            cor_x.append(_corr(preds[w] - ps_val, truth[w] - ps_val))
        cor_x = np.array(cor_x)
        print(f"  {name:12s} pooled={pooled:7.3f} median={np.median(vals):6.2f}"
              f" p90={np.percentile(vals,90):6.2f} p95={np.percentile(vals,95):6.2f}"
              f" max={vals.max():7.2f} n_cat(>15)={int((vals>15).sum()):3d}"
              f" | hard={ph:6.2f} easy={pe:6.2f}"
              f" | corr_med={np.nanmedian(cor):.3f}")
    # per-hard-well breakdown
    print("\n==== hard wells (per-well RMSE) ====")
    hdr = "  well      " + "".join(f"{n:>10s}" for n in names)
    print(hdr)
    for w in hard:
        row = "  %-8s" % w
        for name in names:
            r = float(np.sqrt(np.mean((results[w][name] - truth[w]) ** 2)))
            row += f"{r:10.2f}"
        print(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    import multiprocessing as mp

    wells = load_dataset(data_root(), "train")
    all_ids = sorted(wells.keys())
    if a.full:
        subset = all_ids
    else:
        hard = [w for w in HARD if w in wells]
        rng = np.random.default_rng(a.seed)
        pool = [w for w in all_ids if w not in hard]
        rng.shuffle(pool)
        subset = hard + pool[:(a.subset if a.subset is not None else 27)]

    t0 = time.time()
    with mp.Pool(a.procs, initializer=_init, initargs=(wells,)) as p:
        res_list = p.map(_work, subset)
    results = {wid: out for wid, out, _ in res_list}
    confs = {wid: c for wid, _, c in res_list}
    dt = time.time() - t0
    print(f"[solve] {len(subset)} wells in {dt:.1f}s on {a.procs} procs "
          f"({dt/len(subset)*1000:.0f} ms/well)")
    for name in CONFIGS:
        cv = np.array([confs[w][name] for w in results])
        print(f"  mean confidence[{name}] = {cv.mean():.3f}")
    _report(results, set(w for w in HARD if w in results))


if __name__ == "__main__":
    main()
