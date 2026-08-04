import numpy as np
from tvt.gating import confidence_blend


def test_blend_endpoints_and_middle():
    tvt_hat = np.array([10.0, 10.0, 10.0])
    prior = np.array([0.0, 0.0, 0.0])
    ent = np.array([0.0, 1.0, 2.0])   # lo=0.5, hi=1.5 -> weights 0, 0.5, 1
    out = confidence_blend(tvt_hat, prior, ent, ent_lo=0.5, ent_hi=1.5)
    assert np.allclose(out, [10.0, 5.0, 0.0])
