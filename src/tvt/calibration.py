from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import TheilSenRegressor
from .resample import sample_curve

def fit_gr_affine(lat_tvt, lat_gr, typewell: pd.DataFrame):
    lat_tvt = np.asarray(lat_tvt, float); lat_gr = np.asarray(lat_gr, float)
    target = sample_curve(typewell["TVT"].to_numpy(), typewell["GR"].to_numpy(), lat_tvt)
    m = ~(np.isnan(lat_gr) | np.isnan(target))
    X = lat_gr[m].reshape(-1, 1); yv = target[m]
    if X.shape[0] < 10:
        return 1.0, 0.0
    reg = TheilSenRegressor(random_state=0, max_subpopulation=2000).fit(X, yv)
    return float(reg.coef_[0]), float(reg.intercept_)

def apply_gr_affine(gr, a, b):
    return a * np.asarray(gr, float) + b
