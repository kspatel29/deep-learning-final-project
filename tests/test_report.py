import numpy as np
from tvt.report import run_stage_report

def test_report_has_delta_and_rows():
    truth = {"a": np.zeros(10), "b": np.zeros(10)}
    stages = {
        "persistence": {"a": np.full(10, 5.0), "b": np.full(10, 5.0)},
        "prior":       {"a": np.full(10, 1.0), "b": np.full(10, 1.0)},
    }
    df = run_stage_report(stages, truth)
    assert list(df.index) == ["persistence", "prior"]
    assert df.loc["persistence", "pooled"] > df.loc["prior", "pooled"]
    assert df.loc["prior", "delta_pooled"] < 0  # improved
