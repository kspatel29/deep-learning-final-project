import numpy as np
from tvt.corridor import build_corridor
from tvt.cost_volume import ncc, build_cost_volume


def test_ncc_identity_and_shift():
    x = np.sin(np.linspace(0, 6, 50))
    assert ncc(x, x) > 0.999
    assert ncc(x, -x) < -0.999
    assert abs(ncc(x, np.ones_like(x))) < 1e-9  # zero-variance -> 0


def test_value_match_localizes_true_tvt():
    # Near-horizontal well (slope 0.02 ft-TVT / ft-MD). GR is a distinctive,
    # locally-monotone function of TVT over the band -> the absolute value match
    # alone must place the minimum at the true TVT.
    n = 400
    md = np.arange(n, dtype=float)
    true_tvt = 1000.0 + 0.02 * md
    def gr_of_tvt(t):
        return 50.0 + 8.0 * (t - 1000.0)  # monotone over the corridor band
    lat_gr = gr_of_tvt(true_tvt)
    tw_tvt = np.linspace(999.0, 1010.0, 2000)
    tw_gr = gr_of_tvt(tw_tvt)
    ps = 150
    prior_traj = true_tvt[ps + 1:]
    prior_slope = np.full(n - ps - 1, 0.02)
    corridor = build_corridor(prior_traj, tvt_min=999.0, tvt_max=1010.0,
                              band_ft=3.0, bin_ft=0.1)
    refs = [(tw_tvt, tw_gr)]
    cost = build_cost_volume(md[ps + 1:], lat_gr[ps + 1:], refs, corridor,
                             prior_traj, prior_slope, scales=(15.0,), n_slopes=1,
                             value_weight=1.0, ncc_weight=0.0, prior_penalty=0.0)
    r = 100
    best_bin = int(np.nanargmin(cost[r]))
    assert abs(corridor.tvt_grid[best_bin] - prior_traj[r]) < 0.5


def test_ncc_shape_localizes_true_tvt():
    # Oscillatory GR so NCC shape carries the signal; perfect slope isolates the match.
    n = 400
    md = np.arange(n, dtype=float)
    true_tvt = 1000.0 + 0.02 * md
    def gr_of_tvt(t):
        return 50.0 + 20.0 * np.sin((t - 1000.0) * 3.0)
    lat_gr = gr_of_tvt(true_tvt)
    tw_tvt = np.linspace(999.0, 1010.0, 4000)
    tw_gr = gr_of_tvt(tw_tvt)
    ps = 150
    prior_traj = true_tvt[ps + 1:]
    prior_slope = np.full(n - ps - 1, 0.02)
    corridor = build_corridor(prior_traj, tvt_min=999.0, tvt_max=1010.0,
                              band_ft=1.0, bin_ft=0.05)
    refs = [(tw_tvt, tw_gr)]
    cost = build_cost_volume(md[ps + 1:], lat_gr[ps + 1:], refs, corridor,
                             prior_traj, prior_slope, scales=(30.0, 60.0), n_slopes=1,
                             value_weight=0.0, ncc_weight=1.0, prior_penalty=0.0)
    r = 100
    best_bin = int(np.nanargmin(cost[r]))
    assert abs(corridor.tvt_grid[best_bin] - prior_traj[r]) < 0.5


def test_out_of_band_is_inf():
    # prior sweeps 1000 -> 1004 so the grid is wider than any single row's band.
    prior_traj = np.array([1000.0, 1004.0])
    prior_slope = np.array([0.02, 0.02])
    corridor = build_corridor(prior_traj, tvt_min=995.0, tvt_max=1005.0,
                              band_ft=1.0, bin_ft=0.5)
    md = np.array([10.0, 11.0])
    lat = np.array([50.0, 50.0])
    refs = [(np.linspace(995, 1005, 100), np.linspace(0, 100, 100))]
    cost = build_cost_volume(md, lat, refs, corridor, prior_traj, prior_slope,
                             scales=(15.0,), n_slopes=1, value_weight=1.0, ncc_weight=0.0)
    # row 0 band is ~[999,1001]; the last grid bin (~1005) is out of band -> +inf
    assert np.isinf(cost[0, -1])
    assert np.isfinite(cost[0, corridor.lo[0]])
    assert np.isfinite(cost[0, corridor.hi[0]])


def test_nan_gr_row_stays_feasible():
    # A NaN lateral-GR reading must NOT make the whole cost row infeasible;
    # in-band bins stay finite (fall back to prior/NCC) so forward_backward
    # keeps a valid posterior instead of overflowing its -1e12 log-sentinel.
    prior_traj = np.array([1000.0, 1000.0, 1000.0])
    prior_slope = np.array([0.0, 0.0, 0.0])
    corridor = build_corridor(prior_traj, tvt_min=995.0, tvt_max=1005.0,
                              band_ft=3.0, bin_ft=0.5)
    md = np.array([10.0, 11.0, 12.0])
    lat = np.array([50.0, np.nan, 50.0])  # middle row GR missing
    refs = [(np.linspace(995, 1005, 100), np.linspace(0, 100, 100))]
    cost = build_cost_volume(md, lat, refs, corridor, prior_traj, prior_slope,
                             scales=(15.0,), n_slopes=1, value_weight=1.0,
                             ncc_weight=0.0, prior_penalty=0.05)
    in_band = cost[1, corridor.lo[1]:corridor.hi[1] + 1]
    assert np.isfinite(in_band).any(), "NaN-GR row must keep >=1 feasible in-band bin"
    assert not np.isnan(cost[1]).any(), "cost row must never contain NaN"
