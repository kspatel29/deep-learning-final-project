import numpy as np
import pandas as pd
from tvt.io import WellData
from tvt.prior import fit_marker_surface
from tvt.solver import solve_well, SolverConfig

A_TOP, BX, BY = 12000.0, 0.02, -0.03


def _gr_of_tvt(t):
    # distinctive, locally-informative GR profile in TVT
    return 70.0 + 0.9 * (t - 12000.0) + 12.0 * np.sin((t - 12000.0) * 0.7)


def _marker_gr_well(wid, x0, y0, const, n=300, ps=100, seed=0):
    rng = np.random.default_rng(seed)
    x = x0 + np.arange(n) * 3.0
    y = y0 + np.arange(n) * 2.0
    top = A_TOP + BX * x + BY * y
    # smooth vertical build so TVT wanders by tens of ft across the well
    z = -11000.0 + np.cumsum(rng.normal(0, 0.6, n))
    tvt = top - z + const
    gr = _gr_of_tvt(tvt)
    feats = pd.DataFrame({"MD": np.arange(n, dtype=float), "X": x, "Y": y, "Z": z,
                          "GR": gr,
                          "TVT_input": [tvt[i] if i <= ps else np.nan for i in range(n)]})
    tw_tvt = np.linspace(tvt.min() - 20, tvt.max() + 20, 4000)
    tw = pd.DataFrame({"TVT": tw_tvt, "GR": _gr_of_tvt(tw_tvt)})
    tops = pd.DataFrame({"ANCC": top, "ASTNU": top - 170, "ASTNL": top - 200,
                         "EGFDU": top - 275, "EGFDL": top - 310, "BUDA": top - 450})
    return WellData(wid, feats, tvt, tw, ps, n, tops=tops)


def test_solver_beats_persistence_on_synthetic():
    wells = {f"w{i}": _marker_gr_well(f"w{i}", x0=500 * i, y0=300 * i,
                                      const=100.0 * i, seed=i) for i in range(8)}
    target = wells["w3"]
    surf = fit_marker_surface({k: v for k, v in wells.items() if k != "w3"},
                              exclude_pad=None, marker="ANCC", cell_ft=25.0)
    cfg = SolverConfig(band_ft=20.0, bin_ft=0.25, n_slopes=1, ncc_weight=0.5,
                       prior_penalty=0.02)
    res = solve_well(target, target.ps_index, surf, cfg)
    idx = np.arange(target.ps_index + 1, target.n_rows)
    truth = target.tvt_true[idx]
    assert res["pred"].shape == truth.shape
    solver_rmse = float(np.sqrt(np.mean((res["pred"] - truth) ** 2)))
    pers_rmse = float(np.sqrt(np.mean((target.tvt_true[target.ps_index] - truth) ** 2)))
    assert solver_rmse < pers_rmse
