from __future__ import annotations
import numpy as np
import pandas as pd
from .metric import rmse_report

def run_stage_report(preds_by_stage, truth, catastrophe_ft: float = 15.0) -> pd.DataFrame:
    rows = {}
    for stage, preds in preds_by_stage.items():
        rows[stage] = rmse_report(preds, truth, catastrophe_ft=catastrophe_ft)
    df = pd.DataFrame(rows).T[["pooled","mean","median","p90","p95","max","n_catastrophic","total_feet"]]
    df["delta_pooled"] = df["pooled"].diff()
    return df
