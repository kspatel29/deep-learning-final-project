import numpy as np
from tvt.io import load_dataset, data_root
from tvt.cv import pad_id, eval_slice
from tvt.prior import fit_marker_surface
from tvt.baselines import marker_prior_predict
from tvt.solver import SolverConfig
from tvt.corridor import build_corridor
from tvt.calibration import fit_gr_affine, apply_gr_affine
from tvt.resample import sample_curve

WORST10 = ["1b1eba53","86454a6f","a959858c","2fd68f7b","5f4d2a52",
           "f88ddb26","ba48188d","389ae58f","f6d009f4","43e16325"]
rng = np.random.default_rng(0)
wells = load_dataset(data_root(), "train")
all_ids = sorted(wells.keys())
hard = [w for w in WORST10 if w in wells]
pool = [w for w in all_ids if w not in hard]; rng.shuffle(pool)
subset = hard + pool[:30]
subset_pads = {pad_id(wells[w]) for w in subset}
train_for_surface = {w: wd for w, wd in wells.items() if pad_id(wd) not in subset_pads}
surface = fit_marker_surface(train_for_surface, exclude_pad=None, marker="ANCC",
                             cell_ft=100.0, max_points=1000, rng=np.random.default_rng(0))

def analyze(w):
    wd = wells[w]; ps = wd.ps_index
    idx = eval_slice(wd.n_rows, ps)
    md = wd.features["MD"].to_numpy(); gr = wd.features["GR"].to_numpy()
    prior_traj = marker_prior_predict(wd, ps, surface)
    pre = np.arange(0, ps+1)
    a,b = fit_gr_affine(wd.features["TVT_input"].to_numpy()[pre], gr[pre], wd.typewell)
    cal_gr = apply_gr_affine(gr, a, b)
    tw_tvt = wd.typewell["TVT"].to_numpy(); tw_gr = apply_gr_affine(wd.typewell["GR"].to_numpy(), a, b)
    pre_tvt = wd.features["TVT_input"].to_numpy()[pre]; pre_gr = cal_gr[pre]
    print(f"\n===== {w} =====")
    print(f"  GR raw nan in eval: {np.isnan(gr[idx]).sum()}/{len(idx)}   cal_gr nan in eval: {np.isnan(cal_gr[idx]).sum()}")
    print(f"  affine a={a:.4f} b={b:.4f}")
    print(f"  typewell TVT support: [{np.nanmin(tw_tvt):.1f},{np.nanmax(tw_tvt):.1f}]  nan in tw_gr:{np.isnan(tw_gr).sum()}")
    print(f"  pre-PS TVT_input support: [{np.nanmin(pre_tvt):.1f},{np.nanmax(pre_tvt):.1f}]  nan pre_gr:{np.isnan(pre_gr).sum()}")
    tw_min=float(wd.typewell["TVT"].min()); tw_max=float(wd.typewell["TVT"].max())
    corridor = build_corridor(prior_traj, tw_min, tw_max, band_ft=40.0, bin_ft=0.5)
    grid = corridor.tvt_grid
    all_gr = np.concatenate([tw_gr, pre_gr]); gr_scale = float(np.nanstd(all_gr)) or 1.0
    refs = [(tw_tvt, tw_gr),(pre_tvt, pre_gr)]
    ref_support = [(float(np.nanmin(t)), float(np.nanmax(t))) for t,_ in refs]
    # examine a handful of rows
    for i in [0, 1000, 2000, 3000]:
        if i>=len(idx): continue
        lo,hi = corridor.lo[i], corridor.hi[i]
        cand = grid[np.arange(lo,hi+1)]
        vc = np.full(cand.size, np.inf)
        for (rt,rg),(sl,sh) in zip(refs, ref_support):
            rv = sample_curve(rt,rg,cand)
            v = ((cal_gr[idx][i]-rv)/gr_scale)**2
            v = np.where((cand<sl)|(cand>sh), np.inf, v)
            vc = np.minimum(vc, v)
        print(f"  row {i}: cal_gr={cal_gr[idx][i]:.3f}  prior={prior_traj[i]:.1f}  cand[{cand.min():.1f},{cand.max():.1f}]  value_cost finite={np.isfinite(vc).sum()}/{vc.size}  nan={np.isnan(vc).sum()}")

for w in ["ae069086","a959858c"]:
    analyze(w)
