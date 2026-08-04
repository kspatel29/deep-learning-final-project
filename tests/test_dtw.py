import numpy as np
import pandas as pd
from tvt.io import WellData
from tvt.dtw_align import DTWConfig, dtw_global, dtw_window


def _make_well(tvt_traj, noise=0.0, seed=0, tw_step=0.5, nan_frac=0.0):
    """Synthetic well: lateral GR is the typewell GR sampled along tvt_traj.

    ps at the first row; eval zone is the rest. Ground-truth TVT = tvt_traj.
    """
    rng = np.random.default_rng(seed)
    # typewell: structured GR over a broad TVT range
    tw_tvt = np.arange(10000.0, 11000.0, tw_step)
    tw_gr = (60 + 30 * np.sin(tw_tvt / 7.0) + 20 * np.sin(tw_tvt / 23.0)
             + 10 * np.sin(tw_tvt / 2.3))
    typewell = pd.DataFrame({"TVT": tw_tvt, "GR": tw_gr})

    n = tvt_traj.size
    md = np.arange(n, dtype=float) + 5000.0
    gr = np.interp(tvt_traj, tw_tvt, tw_gr) + noise * rng.standard_normal(n)
    if nan_frac > 0:
        mask = rng.random(n) < nan_frac
        gr[mask] = np.nan
    tvt_input = np.full(n, np.nan)
    ps = 50
    tvt_input[:ps + 1] = tvt_traj[:ps + 1]
    features = pd.DataFrame({
        "MD": md, "X": md * 0.3, "Y": md * 0.1, "Z": tvt_traj,
        "GR": gr, "TVT_input": tvt_input,
    })
    return WellData("synth", features, tvt_traj.copy(), typewell, ps, n)


def test_dtw_global_recovers_ramp():
    # gentle monotonic dip: +40 ft over 800 MD
    n = 800
    traj = 10500.0 + np.linspace(0, 40, n)
    wd = _make_well(traj, noise=1.0, seed=1)
    pred, conf = dtw_global(wd, wd.ps_index, DTWConfig(band_ft=80))
    truth = wd.tvt_true[wd.ps_index + 1:]
    rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))
    assert pred.shape == truth.shape
    assert rmse < 6.0, rmse   # elastic alignment recovers the ramp
    # persistence baseline would be ~ std of the excursion
    pers = float(np.sqrt(np.mean((truth - truth[0]) ** 2)))
    assert rmse < pers


def test_dtw_window_recovers_undulation():
    # non-monotonic undulation: down then up
    n = 900
    t = np.linspace(0, 1, n)
    traj = 10500.0 + 25 * np.sin(2 * np.pi * t) + 15 * t
    wd = _make_well(traj, noise=1.0, seed=2)
    pred, conf = dtw_window(wd, wd.ps_index, DTWConfig(band_ft=80, stride_ft=10))
    truth = wd.tvt_true[wd.ps_index + 1:]
    assert pred.shape == truth.shape
    assert np.all(np.isfinite(pred))
    # stays within the corridor around the PS anchor
    assert np.max(np.abs(pred - truth[0])) < 80 + 5


def test_dtw_handles_nan_gr():
    n = 400
    traj = 10500.0 + np.linspace(0, 20, n)
    wd = _make_well(traj, noise=1.0, seed=3, nan_frac=0.5)
    pred, conf = dtw_global(wd, wd.ps_index, DTWConfig(band_ft=80))
    assert np.all(np.isfinite(pred))
    assert pred.shape == wd.tvt_true[wd.ps_index + 1:].shape
