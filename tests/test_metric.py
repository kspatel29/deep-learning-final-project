import numpy as np, pytest
from tvt.metric import pooled_rmse, per_well_rmse, rmse_report

def test_pooled_is_length_weighted():
    # well A: 1 foot, error 10; well B: 99 feet, error 0 -> pooled = sqrt(100/100)=1
    preds = {"A": np.array([10.0]), "B": np.zeros(99)}
    truth = {"A": np.array([0.0]),  "B": np.zeros(99)}
    assert pooled_rmse(preds, truth) == pytest.approx(1.0)

def test_per_well_rmse_values():
    preds = {"A": np.array([3.0, 4.0])}
    truth = {"A": np.array([0.0, 0.0])}
    assert per_well_rmse(preds, truth)["A"] == pytest.approx(np.sqrt((9+16)/2))

def test_report_catastrophe_count():
    preds = {"A": np.full(10, 20.0), "B": np.zeros(10)}
    truth = {"A": np.zeros(10),      "B": np.zeros(10)}
    rep = rmse_report(preds, truth, catastrophe_ft=15.0)
    assert rep["n_catastrophic"] == 1
    assert rep["n_wells"] == 2
    assert rep["max"] == pytest.approx(20.0)
