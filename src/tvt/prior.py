from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from .io import WellData
from .cv import pad_id

@dataclass
class SpatialPrior:
    gp: GaussianProcessRegressor
    trend_coef: np.ndarray   # [bx, by]
    trend_intercept: float
    x_mean: np.ndarray       # [mx, my] for centring

    def predict(self, X, Y, return_std: bool = False):
        # NOTE: GP return_std does an O(m^2 * n_query) triangular solve (m =
        # #training points). For the point prediction we only need the mean
        # (O(m * n_query)); computing std over ~590k rows/fold is what made the
        # full-dataset run hang. Only request std when explicitly asked for.
        P = np.column_stack([np.asarray(X, float), np.asarray(Y, float)])
        Pc = P - self.x_mean
        trend = Pc @ self.trend_coef + self.trend_intercept
        if return_std:
            resid_mean, resid_std = self.gp.predict(Pc, return_std=True)
            return trend + resid_mean, resid_std
        resid_mean = self.gp.predict(Pc, return_std=False)
        return trend + resid_mean, None

def _collect_points(wells, exclude_pad, cell_ft):
    xs, ys, ts = [], [], []
    for wd in wells.values():
        if wd.tvt_true is None:
            continue
        if exclude_pad is not None and pad_id(wd) == exclude_pad:
            continue
        xs.append(wd.features["X"].to_numpy())
        ys.append(wd.features["Y"].to_numpy())
        ts.append(wd.tvt_true)
    x = np.concatenate(xs); y = np.concatenate(ys); t = np.concatenate(ts)
    # spatial binning: median TVT per cell -> tractable, de-duplicated samples
    gx = np.round(x / cell_ft).astype(np.int64)
    gy = np.round(y / cell_ft).astype(np.int64)
    keys = gx.astype(np.int64) * 1_000_003 + gy
    order = np.argsort(keys)
    keys_s, x_s, y_s, t_s = keys[order], x[order], y[order], t[order]
    bounds = np.concatenate([[0], np.nonzero(np.diff(keys_s))[0] + 1, [len(keys_s)]])
    bx, by, bt = [], [], []
    for i in range(len(bounds) - 1):
        sl = slice(bounds[i], bounds[i + 1])
        bx.append(x_s[sl].mean()); by.append(y_s[sl].mean()); bt.append(np.median(t_s[sl]))
    return np.array(bx), np.array(by), np.array(bt)

def _collect_marker_points(wells, exclude_pad, marker, cell_ft):
    """Pool (X, Y, marker_elevation) from all wells except `exclude_pad`.

    Uses the OTHER wells' offset-well marker elevations (never the target's own
    tops -> leakage-safe). `marker` names the representative parallel top
    (default ANCC); all 6 tops are parallel so any one carries the surface shape.
    Cell-median binning gives tractable, de-duplicated samples of top(X,Y).
    """
    xs, ys, ts = [], [], []
    for wd in wells.values():
        if wd.tops is None or marker not in wd.tops.columns:
            continue
        if exclude_pad is not None and pad_id(wd) == exclude_pad:
            continue
        m = wd.tops[marker].to_numpy(dtype=float)
        good = np.isfinite(m)
        xs.append(wd.features["X"].to_numpy()[good])
        ys.append(wd.features["Y"].to_numpy()[good])
        ts.append(m[good])
    x = np.concatenate(xs); y = np.concatenate(ys); t = np.concatenate(ts)
    gx = np.round(x / cell_ft).astype(np.int64)
    gy = np.round(y / cell_ft).astype(np.int64)
    keys = gx.astype(np.int64) * 1_000_003 + gy
    order = np.argsort(keys)
    keys_s, x_s, y_s, t_s = keys[order], x[order], y[order], t[order]
    bounds = np.concatenate([[0], np.nonzero(np.diff(keys_s))[0] + 1, [len(keys_s)]])
    bx, by, bt = [], [], []
    for i in range(len(bounds) - 1):
        sl = slice(bounds[i], bounds[i + 1])
        bx.append(x_s[sl].mean()); by.append(y_s[sl].mean()); bt.append(np.median(t_s[sl]))
    return np.array(bx), np.array(by), np.array(bt)

def _fit_surface(bx, by, bt, max_points, rng, n_restarts):
    """Universal-kriging surface: linear areal trend + RBF-GP residual.

    Shared by the raw-TVT prior and the marker-elevation surface; only the
    target values `bt` differ.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if len(bx) > max_points:
        sel = rng.choice(len(bx), size=max_points, replace=False)
        bx, by, bt = bx[sel], by[sel], bt[sel]
    P = np.column_stack([bx, by])
    x_mean = P.mean(axis=0)
    Pc = P - x_mean
    A = np.column_stack([Pc, np.ones(len(Pc))])
    coef, *_ = np.linalg.lstsq(A, bt, rcond=None)
    trend_coef = coef[:2]; trend_intercept = float(coef[2])
    resid = bt - (Pc @ trend_coef + trend_intercept)
    scale = float(np.std(Pc)) or 1.0
    kernel = (ConstantKernel(1.0, (1e-2, 1e4))
              * RBF([scale, scale], [(scale*1e-2, scale*1e2)] * 2)
              + WhiteKernel(1.0, (1e-3, 1e3)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=n_restarts,
                                  random_state=0).fit(Pc, resid)
    return SpatialPrior(gp, trend_coef, trend_intercept, x_mean)

def fit_spatial_prior(wells, exclude_pad, cell_ft=100.0, max_points=4000, rng=None, n_restarts=1):
    """OLD prior: krige raw absolute TVT (dominated by per-well const + build Z)."""
    bx, by, bt = _collect_points(wells, exclude_pad, cell_ft)
    return _fit_surface(bx, by, bt, max_points, rng, n_restarts)

def fit_marker_surface(wells, exclude_pad, marker="ANCC", cell_ft=100.0,
                       max_points=4000, rng=None, n_restarts=1):
    """CORRECTED prior: krige the geological marker-elevation surface top(X,Y)
    from all OTHER wells' tops. Returns a SpatialPrior whose .predict(X,Y)
    gives the marker elevation; combine with the known Z and a PS-calibrated
    constant via baselines.marker_prior_predict."""
    bx, by, bt = _collect_marker_points(wells, exclude_pad, marker, cell_ft)
    return _fit_surface(bx, by, bt, max_points, rng, n_restarts)

def leave_one_pad_out_prior(wells, held_well_id, cell_ft=100.0, rng=None):
    return fit_spatial_prior(wells, exclude_pad=pad_id(wells[held_well_id]),
                             cell_ft=cell_ft, rng=rng)
