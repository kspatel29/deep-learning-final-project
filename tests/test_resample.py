import numpy as np
from tvt.resample import sample_curve, resample_uniform

def test_sample_curve_linear():
    xg = np.array([0., 1., 2.]); yg = np.array([0., 10., 20.])
    out = sample_curve(xg, yg, np.array([0.5, 1.5]))
    assert np.allclose(out, [5., 15.])

def test_resample_uniform_step():
    x = np.array([0., 3.]); y = np.array([0., 6.])
    xu, yu = resample_uniform(x, y, step=1.0)
    assert np.allclose(xu, [0,1,2,3]) and np.allclose(yu, [0,2,4,6])
