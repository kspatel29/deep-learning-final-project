import numpy as np, pandas as pd
from tvt.calibration import fit_gr_affine, apply_gr_affine

def test_recovers_affine():
    tvt = np.linspace(100, 200, 400)
    tw_gr = 50 + 30*np.sin(tvt/5.0)
    typewell = pd.DataFrame({"TVT": tvt, "GR": tw_gr})
    # lateral GR is a scaled/shifted version: lat = 2*tw + 5  -> recover a=0.5, b=-2.5
    lat_gr = 2*tw_gr + 5
    a, b = fit_gr_affine(tvt, lat_gr, typewell)
    assert abs(a - 0.5) < 1e-2 and abs(b - (-2.5)) < 0.5
    assert np.allclose(apply_gr_affine(lat_gr, a, b), tw_gr, atol=1.0)

def test_robust_to_outliers():
    tvt = np.linspace(100, 200, 400)
    tw_gr = 50 + 30*np.sin(tvt/5.0)
    typewell = pd.DataFrame({"TVT": tvt, "GR": tw_gr})
    lat_gr = tw_gr.copy()
    lat_gr[:20] = 9999.0  # spikes
    a, b = fit_gr_affine(tvt, lat_gr, typewell)
    assert abs(a - 1.0) < 0.1 and abs(b) < 5.0
