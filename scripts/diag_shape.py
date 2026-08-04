"""Diagnose whether a windowed GR-shape (NCC) term can carry information.

The slope-warped NCC matches an MD window of lateral GR against the typewell
GR(TVT) over the TVT span the window covers. If the wellbore barely moves in
TVT over a window, the typewell GR(TVT) is ~flat over that span -> no shape to
match -> NCC is noise. This measures, over the eval zone of a sample of wells,
the TVT excursion (max-min of TRUE tvt) inside MD windows of several lengths,
and the corresponding GR dynamic range along the typewell over that span vs the
GR noise. Prints medians so we can conclude whether short/long shape matching is
viable.

Run: ROGII_DATA_ROOT=$DATA python scripts/diag_shape.py
"""
from __future__ import annotations
import numpy as np
from tvt.io import load_dataset, data_root
from tvt.cv import eval_slice
from tvt.resample import sample_curve

WORST10 = ["1b1eba53", "86454a6f", "a959858c", "2fd68f7b", "5f4d2a52",
           "f88ddb26", "ba48188d", "389ae58f", "f6d009f4", "43e16325"]
WINDOWS = [20.0, 40.0, 80.0, 160.0, 320.0]


def main():
    wells = load_dataset(data_root(), "train")
    ids = WORST10 + sorted([w for w in wells if w not in WORST10])[:40]
    print(f"{'well':10s} {'nan%':>5s} " + " ".join(f"exc{int(w):>4d}" for w in WINDOWS)
          + "   grDR/grNoise(@80ft)")
    agg = {w: [] for w in WINDOWS}
    for wid in ids:
        wd = wells[wid]
        ps = wd.ps_index
        idx = eval_slice(wd.n_rows, ps)
        md = wd.features["MD"].to_numpy()[idx]
        tvt = wd.tvt_true[idx]
        gr = wd.features["GR"].to_numpy()[idx]
        nan_frac = float(np.mean(~np.isfinite(gr)))
        tw_tvt = wd.typewell["TVT"].to_numpy()
        tw_gr = wd.typewell["GR"].to_numpy()
        gr_noise = float(np.nanstd(np.diff(tw_gr)))  # local step noise proxy
        excs = []
        for W in WINDOWS:
            e = []
            step = max(1, len(md) // 200)  # subsample windows
            for i in range(0, len(md), step):
                m = (md >= md[i] - W / 2) & (md <= md[i] + W / 2)
                if m.sum() >= 3:
                    e.append(tvt[m].max() - tvt[m].min())
            exc = float(np.median(e)) if e else 0.0
            excs.append(exc)
            agg[W].append(exc)
        # GR dynamic range over the typewell across an 80ft-excursion TVT span
        span = excs[2]  # 80ft window excursion
        c = np.nanmedian(tvt)
        dr = float(np.ptp(sample_curve(tw_tvt, tw_gr,
                    np.linspace(c - span/2, c + span/2, 50)))) if span > 0 else 0.0
        ratio = dr / gr_noise if gr_noise > 1e-6 else 0.0
        print(f"{wid:10s} {nan_frac*100:4.0f}% "
              + " ".join(f"{x:7.2f}" for x in excs) + f"   {ratio:6.1f}")
    print("\n---- median TVT excursion (ft) by MD window over these wells ----")
    for W in WINDOWS:
        print(f"  window {int(W):4d} ft : median excursion = {np.median(agg[W]):6.2f} ft")


if __name__ == "__main__":
    main()
