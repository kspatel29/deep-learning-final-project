from __future__ import annotations
import numpy as np
from .io import WellData
from .cv import eval_slice
from .prior import SpatialPrior

def persistence_predict(wd: WellData, ps_index: int) -> np.ndarray:
    last = float(wd.features["TVT_input"].iloc[ps_index])
    return np.full(len(eval_slice(wd.n_rows, ps_index)), last, dtype=float)

def prior_predict(wd: WellData, ps_index: int, prior: SpatialPrior) -> np.ndarray:
    idx = eval_slice(wd.n_rows, ps_index)
    x = wd.features["X"].to_numpy()[idx]; y = wd.features["Y"].to_numpy()[idx]
    mean, _ = prior.predict(x, y)
    # anchor: remove per-well const so prediction is continuous at PS
    ps_x = float(wd.features["X"].iloc[ps_index]); ps_y = float(wd.features["Y"].iloc[ps_index])
    ps_pred, _ = prior.predict(np.array([ps_x]), np.array([ps_y]))
    offset = float(wd.features["TVT_input"].iloc[ps_index]) - float(ps_pred[0])
    return mean + offset

def marker_prior_predict(wd: WellData, ps_index: int, surface: SpatialPrior) -> np.ndarray:
    """Corrected spatial prior: TVT_pred(row) = top(X,Y) - Z + c.

    `surface` kriges the offset-well marker elevation top(X,Y). We subtract the
    row's KNOWN Z (a real feature, present in test) and add a per-well constant
    `c` calibrated so the prediction equals the known TVT at the PS point:
        c = TVT_input[ps] - (top(X_ps, Y_ps) - Z_ps).
    This isolates the areal geology (small, kriged) from the per-well datum and
    the vertical build (Z, subtracted exactly) that swamped the raw-TVT prior.
    """
    idx = eval_slice(wd.n_rows, ps_index)
    x = wd.features["X"].to_numpy()[idx]; y = wd.features["Y"].to_numpy()[idx]
    z = wd.features["Z"].to_numpy()[idx]
    top, _ = surface.predict(x, y)
    ps_x = float(wd.features["X"].iloc[ps_index]); ps_y = float(wd.features["Y"].iloc[ps_index])
    ps_z = float(wd.features["Z"].iloc[ps_index])
    ps_top, _ = surface.predict(np.array([ps_x]), np.array([ps_y]))
    c = float(wd.features["TVT_input"].iloc[ps_index]) - (float(ps_top[0]) - ps_z)
    return top - z + c
