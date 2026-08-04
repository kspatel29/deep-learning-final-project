import os
import numpy as np, pandas as pd
from tvt.io import load_well, load_dataset, WellData, data_root
from tvt.whitelist import LEAKAGE_COLUMNS

ROOT = data_root()

def _p(split, wid, kind):
    return os.path.join(ROOT, split, f"{wid}__{kind}.csv")

def test_load_single_train_well():
    wd = load_well(_p("train", "000d7d20", "horizontal_well"),
                   _p("train", "000d7d20", "typewell"))
    assert wd.well_id == "000d7d20"
    assert list(wd.features.columns) == ["MD","X","Y","Z","GR","TVT_input"]
    assert not set(wd.features.columns).intersection(LEAKAGE_COLUMNS)
    assert wd.tvt_true is not None and len(wd.tvt_true) == wd.n_rows
    assert wd.features["MD"].is_monotonic_increasing
    # ps_index: rows up to and including ps have TVT_input, after are NaN
    assert wd.features["TVT_input"].iloc[wd.ps_index] == wd.features["TVT_input"].iloc[wd.ps_index]  # not NaN
    assert np.isnan(wd.features["TVT_input"].iloc[wd.ps_index + 1])
    assert list(wd.typewell.columns) == ["TVT","GR"]
    # tops present for train wells, aligned to features, and kept OUT of features
    assert wd.tops is not None and len(wd.tops) == wd.n_rows
    assert "ANCC" in wd.tops.columns
    assert not set(wd.tops.columns).intersection(wd.features.columns)
    # verified structural identity: TVT = (ANCC - Z) + per-well const (const ~ std 0)
    resid = wd.tvt_true - (wd.tops["ANCC"].to_numpy() - wd.features["Z"].to_numpy())
    assert float(np.nanstd(resid)) < 0.1

def test_load_test_well_has_no_truth():
    wd = load_well(_p("test", "000d7d20", "horizontal_well"),
                   _p("test", "000d7d20", "typewell"))
    assert wd.tvt_true is None
    assert wd.tops is None  # test wells lack marker columns

def test_load_dataset_counts():
    train = load_dataset(ROOT, "train")
    assert len(train) == 773
    test = load_dataset(ROOT, "test")
    assert len(test) == 3
