import numpy as np
from tvt.io import load_dataset, data_root
from tvt.cv import pad_id, eval_slice
from tvt.prior import fit_marker_surface
from tvt.baselines import marker_prior_predict
from tvt.solver import SolverConfig
from tvt.corridor import build_corridor
from tvt.cost_volume import build_cost_volume
from tvt.dp import forward_backward, posterior_mean
from tvt.calibration import fit_gr_affine, apply_gr_affine

WORST10 = ["1b1eba53","86454a6f","a959858c","2fd68f7b","5f4d2a52",
           "f88ddb26","ba48188d","389ae58f","f6d009f4","43e16325"]
rng = np.random.default_rng(0)
wells = load_dataset(data_root(), "train")
all_ids = sorted(wells.keys())
hard = [w for w in WORST10 if w in wells]
pool = [w for w in all_ids if w not in hard]
rng.shuffle(pool)
subset = hard + pool[:30]
subset_pads = {pad_id(wells[w]) for w in subset}
train_for_surface = {w: wd for w, wd in wells.items() if pad_id(wd) not in subset_pads}
surface = fit_marker_surface(train_for_surface, exclude_pad=None, marker="ANCC",
                             cell_ft=100.0, max_points=1000, rng=np.random.default_rng(0))

def rebuild(w, cfg):
    wd = wells[w]; ps = wd.ps_index
    idx = eval_slice(wd.n_rows, ps)
    md = wd.features["MD"].to_numpy(); gr = wd.features["GR"].to_numpy()
    prior_traj = marker_prior_predict(wd, ps, surface)
    xq = wd.features["X"].to_numpy()[idx]; yq = wd.features["Y"].to_numpy()[idx]
    _, prior_std = surface.predict(xq, yq, return_std=True)
    dmd = np.gradient(md[idx]); prior_slope = np.gradient(prior_traj)/np.where(dmd==0,1.0,dmd)
    pre = np.arange(0, ps+1)
    a,b = fit_gr_affine(wd.features["TVT_input"].to_numpy()[pre], gr[pre], wd.typewell)
    cal_gr = apply_gr_affine(gr, a, b)
    tw_cal_gr = apply_gr_affine(wd.typewell["GR"].to_numpy(), a, b)
    refs = [(wd.typewell["TVT"].to_numpy(), tw_cal_gr),
            (wd.features["TVT_input"].to_numpy()[pre], cal_gr[pre])]
    tw_min=float(wd.typewell["TVT"].min()); tw_max=float(wd.typewell["TVT"].max())
    corridor = build_corridor(prior_traj, tw_min, tw_max, band_ft=cfg.band_ft, bin_ft=cfg.bin_ft)
    cost = build_cost_volume(md[idx], cal_gr[idx], refs, corridor, prior_traj, prior_slope,
        scales=cfg.scales, n_slopes=cfg.n_slopes, slope_range=cfg.slope_range,
        value_weight=cfg.value_weight, ncc_weight=cfg.ncc_weight,
        gr_scale=cfg.gr_scale, prior_penalty=cfg.prior_penalty, prior_std=prior_std)
    prior_increment = np.diff(prior_traj)
    P = forward_backward(cost, corridor.tvt_grid, prior_increment,
        slope_sigma=cfg.slope_sigma, jump_penalty=cfg.jump_penalty, beta=cfg.beta, max_step_ft=cfg.max_step_ft)
    grid = corridor.tvt_grid
    pmean = posterior_mean(P, grid)
    truth = wd.tvt_true[idx]
    print(f"\n===== {w} =====")
    print(f"  grid range [{grid.min():.1f},{grid.max():.1f}]  nbins={grid.size}")
    print(f"  P finite? {np.isfinite(P).all()}  P min={np.nanmin(P):.3e} max={np.nanmax(P):.3e}")
    print(f"  P row-sum: min={np.nanmin(P.sum(1)):.4f} max={np.nanmax(P.sum(1)):.4f}")
    print(f"  cost finite frac in-band? nrows with all-inf: {np.sum(~np.isfinite(cost).any(axis=1))}")
    print(f"  cost in-band min/median/max: {np.nanmin(cost[np.isfinite(cost)]):.2f}/{np.nanmedian(cost[np.isfinite(cost)]):.2f}/{np.nanmax(cost[np.isfinite(cost)]):.2f}")
    print(f"  pmean min={pmean.min():.1f} max={pmean.max():.1f}")
    # rows where pmean out of grid
    oob = (pmean < grid.min()-1e-6) | (pmean > grid.max()+1e-6)
    print(f"  frac pmean OUT of grid: {oob.mean():.3f}")
    if oob.any():
        r = np.where(oob)[0][0]
        print(f"  first OOB row {r}: pmean={pmean[r]:.1f}  P[r] sum={P[r].sum():.4f} min={P[r].min():.3e} max={P[r].max():.3e}")
        print(f"    argmax bin tvt={grid[np.argmax(P[r])]:.1f}  #neg={np.sum(P[r]<0)}  #>1={np.sum(P[r]>1)}")

cfg = SolverConfig(band_ft=40.0, bin_ft=0.5, ncc_weight=0.0, n_slopes=1, prior_penalty=0.05)
for w in ["ae069086","a959858c"]:
    rebuild(w, cfg)
