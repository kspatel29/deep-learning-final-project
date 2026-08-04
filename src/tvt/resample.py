from __future__ import annotations
import numpy as np

def sample_curve(x_grid, y_grid, x_query):
    x = np.asarray(x_grid, float); y = np.asarray(y_grid, float)
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    order = np.argsort(x)
    return np.interp(np.asarray(x_query, float), x[order], y[order])

def resample_uniform(x, y, step):
    x = np.asarray(x, float); y = np.asarray(y, float)
    xu = np.arange(x.min(), x.max() + 0.5 * step, step)
    return xu, sample_curve(x, y, xu)
