import numpy as np
from tvt.io import load_dataset, data_root
from tvt.cv import pad_id, eval_slice
from tvt.prior import fit_marker_surface
from tvt.baselines import marker_prior_predict
from tvt.solver import solve_well, SolverConfig
from tvt.corridor import build_corridor
from tvt.cost_volume import build_cost_volume
from tvt.dp import forward_backward, posterior_mean, posterior_entropy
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

def diag(w, cfg):
    wd = wells[w]; ps = wd.ps_index
    idx = eval_slice(wd.n_rows, ps)
    md = wd.features["MD"].to_numpy(); gr = wd.features["GR"].to_numpy()
    truth = wd.tvt_true[idx]
    prior_traj = marker_prior_predict(wd, ps, surface)
    ps_val = float(wd.features["TVT_input"].iloc[ps])
    tw_min = float(wd.typewell["TVT"].min()); tw_max = float(wd.typewell["TVT"].max())
    corridor = build_corridor(prior_traj, tw_min, tw_max, band_ft=cfg.band_ft, bin_ft=cfg.bin_ft)
    out = solve_well(wd, ps, surface, cfg)
    pmean = out["posterior_mean"]; pred = out["pred"]
    grid = corridor.tvt_grid
    print(f"\n===== {w}  cfg(band={cfg.band_ft},ncc={cfg.ncc_weight},pp={cfg.prior_penalty}) =====")
    print(f"  n_eval={len(idx)}  ps_val(TVT_input@ps)={ps_val:.2f}")
    print(f"  truth      : min={truth.min():.2f} max={truth.max():.2f} mean={truth.mean():.2f}  first5={np.round(truth[:5],1)}")
    print(f"  prior_traj : min={prior_traj.min():.2f} max={prior_traj.max():.2f} mean={prior_traj.mean():.2f}  first5={np.round(prior_traj[:5],1)}  RMSE={np.sqrt(np.mean((prior_traj-truth)**2)):.2f}")
    print(f"  typewell TVT range: [{tw_min:.1f}, {tw_max:.1f}]  span={tw_max-tw_min:.1f}")
    print(f"  corridor grid: [{grid[0]:.1f}, {grid[-1]:.1f}]  nbins={grid.size}  band row0=[{grid[corridor.lo[0]]:.1f},{grid[corridor.hi[0]]:.1f}]")
    print(f"  pmean      : min={pmean.min():.2f} max={pmean.max():.2f} mean={pmean.mean():.2f}  first5={np.round(pmean[:5],1)}  RMSE={np.sqrt(np.mean((pmean-truth)**2)):.2f}")
    print(f"  pred       : min={pred.min():.2f} max={pred.max():.2f} mean={pred.mean():.2f}  first5={np.round(pred[:5],1)}  RMSE={np.sqrt(np.mean((pred-truth)**2)):.2f}")
    # is pred inside corridor band?
    in_band = np.mean((pred >= grid[corridor.lo]-1e-6) & (pred <= grid[corridor.hi]+1e-6))
    print(f"  frac pred within per-row band: {in_band:.3f}")
    # where does pred diverge from truth
    err = np.abs(pred - truth)
    print(f"  err first5={np.round(err[:5],1)}  err@[100,1000,-1]={np.round(err[[min(100,len(err)-1),min(1000,len(err)-1),-1]],1)}")

cfg_value = SolverConfig(band_ft=40.0, bin_ft=0.5, ncc_weight=0.0, n_slopes=1, prior_penalty=0.05)
for w in ["ae069086","a959858c","86454a6f"]:
    diag(w, cfg_value)
