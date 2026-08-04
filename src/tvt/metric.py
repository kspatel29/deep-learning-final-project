from __future__ import annotations
import numpy as np

def _check(preds, truth):
    assert set(preds) == set(truth), "prediction/truth wells mismatch"
    for k in preds:
        assert len(preds[k]) == len(truth[k]), f"length mismatch on {k}"

def pooled_rmse(preds: dict[str, np.ndarray], truth: dict[str, np.ndarray]) -> float:
    _check(preds, truth)
    sse = 0.0
    n = 0
    for k in preds:
        e = np.asarray(preds[k], float) - np.asarray(truth[k], float)
        sse += float(np.sum(e * e))
        n += e.size
    return float(np.sqrt(sse / n)) if n else float("nan")

def per_well_rmse(preds, truth) -> dict[str, float]:
    _check(preds, truth)
    out = {}
    for k in preds:
        e = np.asarray(preds[k], float) - np.asarray(truth[k], float)
        out[k] = float(np.sqrt(np.mean(e * e)))
    return out

def rmse_report(preds, truth, catastrophe_ft: float = 15.0) -> dict:
    pw = per_well_rmse(preds, truth)
    vals = np.array(list(pw.values()), float)
    return {
        "pooled": pooled_rmse(preds, truth),
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "p90": float(np.percentile(vals, 90)),
        "p95": float(np.percentile(vals, 95)),
        "max": float(vals.max()),
        "n_wells": int(vals.size),
        "n_catastrophic": int((vals > catastrophe_ft).sum()),
        "total_feet": int(sum(len(v) for v in preds.values())),
    }
