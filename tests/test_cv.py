import numpy as np, pandas as pd
from tvt.io import WellData
from tvt.cv import pad_id, group_kfold_splits, sample_virtual_ps, eval_slice, real_ps_index

def _mk(wid, tw_gr, n=100, ps=40):
    feats = pd.DataFrame({"MD": np.arange(n), "X": 0.0, "Y": 0.0, "Z": 0.0,
                          "GR": 1.0, "TVT_input": [i if i <= ps else np.nan for i in range(n)]})
    tw = pd.DataFrame({"TVT": np.arange(len(tw_gr), dtype=float), "GR": np.asarray(tw_gr, float)})
    return WellData(wid, feats, np.arange(n, dtype=float), tw, ps, n)

def test_shared_typewell_same_pad():
    a, b, c = _mk("a", [1,2,3]), _mk("b", [1,2,3]), _mk("c", [9,9,9])
    assert pad_id(a) == pad_id(b)
    assert pad_id(a) != pad_id(c)

def test_splits_never_cross_pad():
    wells = {w: _mk(w, [1,2,3] if w in "ab" else [4+i,5,6]) for i, w in enumerate("abcdef")}
    rng = np.random.default_rng(0)
    for tr, va in group_kfold_splits(wells, n_splits=3, rng=rng):
        pads_tr = {pad_id(wells[w]) for w in tr}
        pads_va = {pad_id(wells[w]) for w in va}
        assert not pads_tr.intersection(pads_va)

def test_virtual_ps_in_range():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        ps = sample_virtual_ps(1000, rng)
        assert 140 <= ps <= 650

def test_eval_slice():
    idx = eval_slice(10, 6)
    assert idx.tolist() == [7, 8, 9]
