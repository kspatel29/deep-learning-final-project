import numpy as np, pandas as pd
from tvt.io import WellData
from tvt.baselines import persistence_predict

def _mk(n=10, ps=5):
    feats = pd.DataFrame({"MD": np.arange(n), "X": 0.0, "Y": 0.0, "Z": 0.0, "GR": 1.0,
                          "TVT_input": [100.0 + i if i <= ps else np.nan for i in range(n)]})
    return WellData("w", feats, np.arange(n, dtype=float), pd.DataFrame({"TVT":[0.0],"GR":[0.0]}), ps, n)

def test_persistence_is_flat_last_value():
    wd = _mk(n=10, ps=5)
    p = persistence_predict(wd, 5)
    assert p.shape == (4,)
    assert np.allclose(p, 105.0)
