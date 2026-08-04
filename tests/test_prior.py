import numpy as np, pandas as pd
from tvt.io import WellData
from tvt.prior import fit_spatial_prior, fit_marker_surface
from tvt.baselines import prior_predict, marker_prior_predict

def _well(wid, tw_gr, x0, y0, slope=0.01, n=200, ps=80):
    x = x0 + np.arange(n) * 1.0
    y = y0 + np.zeros(n)
    tvt = 1000.0 + slope * (x - x0)          # planar surface F(X,Y)
    feats = pd.DataFrame({"MD": np.arange(n), "X": x, "Y": y, "Z": 0.0, "GR": 1.0,
                          "TVT_input": [tvt[i] if i <= ps else np.nan for i in range(n)]})
    tw = pd.DataFrame({"TVT": np.arange(len(tw_gr), dtype=float), "GR": np.asarray(tw_gr, float)})
    return WellData(wid, feats, tvt, tw, ps, n)

def test_prior_recovers_plane():
    wells = {f"w{i}": _well(f"w{i}", [1,2,3], x0=100*i, y0=0.0) for i in range(6)}
    prior = fit_spatial_prior(wells, exclude_pad=None, cell_ft=20.0)
    mean, std = prior.predict(np.array([250.0]), np.array([0.0]))
    assert abs(mean[0] - (1000.0 + 0.01*250.0)) < 2.0

def test_prior_predict_is_anchored_at_ps():
    wells = {f"w{i}": _well(f"w{i}", [4+i,5,6], x0=100*i, y0=0.0) for i in range(6)}
    target = wells["w2"]
    prior = fit_spatial_prior({k:v for k,v in wells.items() if k!="w2"}, exclude_pad=None, cell_ft=20.0)
    pred = prior_predict(target, target.ps_index, prior)
    # anchored: continuity at PS within a foot
    first_eval_tvt = target.tvt_true[target.ps_index + 1]
    assert abs(pred[0] - first_eval_tvt) < 3.0


# ---- corrected marker-elevation prior ----------------------------------------
# Known planar marker surface top(X,Y)=A + BX*X + BY*Y. Each well has its own
# vertical build Z(row) and its own per-well const, exactly as in the real data
# (TVT = top - Z + const). A leakage-safe surface built from OTHER wells' tops,
# combined with the well's KNOWN Z and a PS-calibrated const, must recover TVT.
A_TOP, BX, BY = 1000.0, 0.02, -0.03

def _marker_well(wid, tw_gr, x0, y0, const, n=200, ps=80, seed=0):
    rng = np.random.default_rng(seed)
    x = x0 + np.arange(n) * 3.0
    y = y0 + np.arange(n) * 2.0
    top = A_TOP + BX * x + BY * y                # planar geological surface
    z = -8000.0 + rng.normal(0, 50, n).cumsum()  # arbitrary per-row build/drift
    tvt = top - z + const                        # exact structural identity
    feats = pd.DataFrame({"MD": np.arange(n), "X": x, "Y": y, "Z": z, "GR": 1.0,
                          "TVT_input": [tvt[i] if i <= ps else np.nan for i in range(n)]})
    tw = pd.DataFrame({"TVT": np.arange(len(tw_gr), dtype=float), "GR": np.asarray(tw_gr, float)})
    # parallel tops: ANCC is the surface; others are constant-shifted copies
    tops = pd.DataFrame({"ANCC": top, "ASTNU": top - 170, "ASTNL": top - 200,
                         "EGFDU": top - 275, "EGFDL": top - 310, "BUDA": top - 450})
    return WellData(wid, feats, tvt, tw, ps, n, tops=tops)

def test_marker_surface_recovers_plane():
    wells = {f"w{i}": _marker_well(f"w{i}", [i,2,3], x0=500*i, y0=300*i, const=100.0*i, seed=i)
             for i in range(8)}
    surf = fit_marker_surface(wells, exclude_pad=None, marker="ANCC", cell_ft=25.0)
    qx, qy = 700.0, 450.0
    mean, _ = surf.predict(np.array([qx]), np.array([qy]))
    assert abs(mean[0] - (A_TOP + BX * qx + BY * qy)) < 2.0

def test_marker_prior_predict_recovers_tvt_and_is_anchored():
    wells = {f"w{i}": _marker_well(f"w{i}", [i,2,3], x0=500*i, y0=300*i, const=100.0*i, seed=i)
             for i in range(8)}
    target = wells["w3"]
    # leave the target out (its own tops never touch the surface)
    surf = fit_marker_surface({k: v for k, v in wells.items() if k != "w3"},
                              exclude_pad=None, marker="ANCC", cell_ft=25.0)
    pred = marker_prior_predict(target, target.ps_index, surf)
    truth = target.tvt_true[target.ps_index + 1:]
    # anchored at PS and recovers the true TVT trajectory (kriging is exact on a plane)
    assert abs(pred[0] - truth[0]) < 3.0
    assert float(np.sqrt(np.mean((pred - truth) ** 2))) < 3.0
