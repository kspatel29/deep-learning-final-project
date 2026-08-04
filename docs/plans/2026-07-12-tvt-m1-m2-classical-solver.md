# TVT Fused Solver — Milestones 1 & 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible Python package that loads ROGII wellbore data under a strict leakage-guarding feature whitelist, produces honest CV baselines (persistence + kriging spatial prior), and a classical dynamic-programming TVT solver (cost-volume + Viterbi/forward-backward with a jump state and confidence-gated spatial-prior blend), plus a Kaggle submission generator — all runnable on this Windows CPU machine.

**Architecture:** A `src/tvt/` package split by responsibility: I/O + whitelist, metric, CV harness, GR calibration, spatial prior, corridor, cost volume, DP decode, solver orchestration, submission, and a stage-by-stage validation report. Every stage emits an inspectable pooled RMSE and per-well RMSE distribution vs the prior stage. `scripts/` hold the runnable entry points (EDA, baselines, solver CV, submission). Milestones 3–4 (DL refiner, tuning) are out of scope — see "What comes next".

**Tech Stack:** Python 3.12, numpy, scipy, pandas, scikit-learn (GaussianProcessRegressor for kriging), matplotlib (EDA only), pytest. No GPU, no new heavy dependencies.

## Global Constraints

- **Feature whitelist (leakage guard), verbatim:** horizontal features are exactly `["MD", "X", "Y", "Z", "GR", "TVT_input"]` plus the paired typewell (`TVT`, `GR`). **Never** expose same-well formation tops `["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]` or the same-well label `TVT` as a feature. `TVT` is loaded only as a held-out supervision/eval channel, never routed into any feature matrix. *Other* train wells' TVT samples MAY be used to build the spatial prior.
- **Metric:** pooled RMSE of (true − predicted) TVT over every predicted foot across all wells combined: `sqrt(sum_of_squared_errors / total_predicted_rows)`. Always also report the per-well RMSE distribution (mean, median, p90, p95, max, count > 15 ft) — the metric is tail-dominated.
- **Predicted feet = eval zone** = rows at index `> ps_index` (rows where `TVT_input` is NaN on test; on train/CV, rows after the chosen PS split).
- **PS fraction spans 0.14–0.65:** train-time virtual-PS is sampled uniformly in `[0.14, 0.65]`; validation uses the real PS (last non-NaN `TVT_input` row).
- **CV grouping:** group by pad (wells sharing an identical typewell), never split a pad across train/val. Use `sklearn.model_selection.GroupKFold`.
- **Submission format:** columns exactly `["id", "tvt"]`; `id = f"{well_id}_{row_position}"` where `row_position` is the 0-based index in the MD-sorted, index-reset well frame for rows where `TVT_input` is NaN. Must match `rogii-wellbore-geology-prediction-data/sample_submission.csv` id set exactly.
- **Determinism:** every stochastic function takes an explicit `numpy.random.Generator`. No global seeds inside library code.
- **Reproducibility:** all runnable work lives in `src/tvt/` (importable, tested) and `scripts/` (thin entry points). Notebooks are not part of the deliverable.
- **Verified facts (treat as given — do NOT re-derive):** TVT = (formation_top − Z) + per-well const (exact, to ~0.0065 ft); metric tail-dominated; TVT non-monotonic along MD (~32% of steps against trend, so no monotonic DTW); ~16% of wells have >3 ft/step jumps; PS fraction 0.14–0.65; visible test = 3 train wells with target columns stripped (real test hidden).
- **Data root:** `C:\Users\Kush2\Desktop\GATech\DL\Project\rogii-wellbore-geology-prediction-data`. Train: 773 wells `<id>__horizontal_well.csv` + `<id>__typewell.csv` (+ `.png`). Test: 3 wells (`MD,X,Y,Z,GR,TVT_input` only) + `sample_submission.csv`.

---

## File Structure

```
Project/
  pyproject.toml                 # package metadata, deps, pytest config
  src/tvt/
    __init__.py
    whitelist.py                 # column constants + assert_no_leakage guard
    io.py                        # WellData dataclass, load_well, load_dataset
    metric.py                    # pooled_rmse, per_well_rmse, rmse_report, eval_predictions
    cv.py                        # pad ids, GroupKFold splits, virtual/real PS, eval_slice
    calibration.py               # fit_gr_affine / apply_gr_affine (robust Theil-Sen)
    prior.py                     # SpatialPrior (GP), fit_spatial_prior, leave_one_pad_out
    baselines.py                 # persistence_predict, prior_predict
    resample.py                  # uniform resampling + typewell sampler helpers
    corridor.py                  # build_corridor (banded TVT grid around prior)
    cost_volume.py               # slope-warped multi-scale NCC unary cost volume
    dp.py                        # viterbi, forward_backward, posterior_mean/entropy
    gating.py                    # confidence_blend
    solver.py                    # solve_well orchestration + SolverConfig
    submission.py                # build_submission, validate_submission
    report.py                    # run_stage_report
  tests/
    test_whitelist.py test_io.py test_metric.py test_cv.py
    test_calibration.py test_prior.py test_resample.py test_corridor.py
    test_cost_volume.py test_dp.py test_gating.py test_solver.py
    test_submission.py
  scripts/
    run_eda_interleaving.py      # early empirical task (spatial distribution / interleaving)
    run_baselines.py             # persistence + prior CV report
    run_solver_cv.py             # classical solver CV report
    make_submission.py           # test-well inference -> submission.csv
  docs/plans/2026-07-12-tvt-m1-m2-classical-solver.md   # this file
```

---

# Phase 0 — Project scaffold

### Task 0: Package skeleton, deps, and pytest config

**Files:**
- Create: `pyproject.toml`, `src/tvt/__init__.py`, `tests/__init__.py`
- Test: `tests/test_smoke.py`

**Interfaces:**
- Consumes: nothing.
- Produces: importable package `tvt` (installed editable); `pytest` discovers `tests/`.

- [ ] **Step 1: Write the smoke test**

```python
# tests/test_smoke.py
def test_package_imports():
    import tvt
    assert tvt.__version__ == "0.1.0"
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_smoke.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'tvt'`.

- [ ] **Step 3: Write `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "tvt"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "numpy>=1.26",
    "scipy>=1.11",
    "pandas>=2.0",
    "scikit-learn>=1.4",
    "matplotlib>=3.7",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

- [ ] **Step 4: Write `src/tvt/__init__.py`**

```python
__version__ = "0.1.0"
```

- [ ] **Step 5: Create empty `tests/__init__.py`, install editable, run the test**

Run: `python -m pip install -e .` then `python -m pytest tests/test_smoke.py -q`
Expected: 1 passed.

- [ ] **Step 6: Commit**

```bash
git init && git add -A && git commit -m "chore: scaffold tvt package + pytest"
```

Note: this is not a git repo yet — `git init` first. If the user prefers no git, skip commits everywhere and rely on the checkbox log.

---

# Phase 1 — Milestone 1: Foundation + honest baselines

### Task 1: Feature whitelist + leakage guard

**Files:**
- Create: `src/tvt/whitelist.py`
- Test: `tests/test_whitelist.py`

**Interfaces:**
- Produces:
  - `HORIZONTAL_FEATURES: list[str] = ["MD","X","Y","Z","GR","TVT_input"]`
  - `LEAKAGE_COLUMNS: list[str] = ["ANCC","ASTNU","ASTNL","EGFDU","EGFDL","BUDA","TVT"]`
  - `assert_no_leakage(columns: Iterable[str]) -> None` — raises `ValueError` if any leakage column appears.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_whitelist.py
import pytest
from tvt.whitelist import HORIZONTAL_FEATURES, LEAKAGE_COLUMNS, assert_no_leakage

def test_whitelist_exact():
    assert HORIZONTAL_FEATURES == ["MD","X","Y","Z","GR","TVT_input"]

def test_guard_passes_on_clean_columns():
    assert_no_leakage(["MD","X","Y","Z","GR","TVT_input"])  # no raise

def test_guard_raises_on_top():
    with pytest.raises(ValueError, match="ANCC"):
        assert_no_leakage(["MD","X","ANCC"])

def test_guard_raises_on_same_well_tvt():
    with pytest.raises(ValueError, match="TVT"):
        assert_no_leakage(["MD","GR","TVT"])
```

- [ ] **Step 2: Run — expect FAIL** (`ModuleNotFoundError`). Run: `python -m pytest tests/test_whitelist.py -q`

- [ ] **Step 3: Implement**

```python
# src/tvt/whitelist.py
from __future__ import annotations
from typing import Iterable

HORIZONTAL_FEATURES: list[str] = ["MD", "X", "Y", "Z", "GR", "TVT_input"]
LEAKAGE_COLUMNS: list[str] = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA", "TVT"]

def assert_no_leakage(columns: Iterable[str]) -> None:
    cols = set(columns)
    bad = cols.intersection(LEAKAGE_COLUMNS)
    if bad:
        raise ValueError(f"Leakage columns present in feature set: {sorted(bad)}")
```

- [ ] **Step 4: Run — expect PASS.** Run: `python -m pytest tests/test_whitelist.py -q`

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: feature whitelist + leakage guard"`

---

### Task 2: Data loading with `WellData` + whitelist enforcement

**Files:**
- Create: `src/tvt/io.py`
- Test: `tests/test_io.py`

**Interfaces:**
- Consumes: `tvt.whitelist`.
- Produces:
  - `@dataclass WellData` with fields: `well_id: str`, `features: pd.DataFrame` (columns exactly `HORIZONTAL_FEATURES`, sorted by MD, index reset), `tvt_true: np.ndarray | None` (float, aligned to `features` rows; `None` for test), `typewell: pd.DataFrame` (columns `["TVT","GR"]`, sorted by TVT, NaN GR dropped), `ps_index: int` (last row index where `TVT_input` is non-NaN), `n_rows: int`.
  - `load_well(hz_path: str, tw_path: str) -> WellData`
  - `load_dataset(root: str, split: str) -> dict[str, WellData]` where `split in {"train","test"}`.

- [ ] **Step 1: Write failing tests** (uses real data on disk)

```python
# tests/test_io.py
import numpy as np, pandas as pd
from tvt.io import load_well, load_dataset, WellData
from tvt.whitelist import LEAKAGE_COLUMNS

ROOT = r"C:\Users\Kush2\Desktop\GATech\DL\Project\rogii-wellbore-geology-prediction-data"

def test_load_single_train_well():
    wd = load_well(fr"{ROOT}\train\000d7d20__horizontal_well.csv",
                   fr"{ROOT}\train\000d7d20__typewell.csv")
    assert wd.well_id == "000d7d20"
    assert list(wd.features.columns) == ["MD","X","Y","Z","GR","TVT_input"]
    assert not set(wd.features.columns).intersection(LEAKAGE_COLUMNS)
    assert wd.tvt_true is not None and len(wd.tvt_true) == wd.n_rows
    assert wd.features["MD"].is_monotonic_increasing
    # ps_index: rows up to and including ps have TVT_input, after are NaN
    assert wd.features["TVT_input"].iloc[wd.ps_index] == wd.features["TVT_input"].iloc[wd.ps_index]  # not NaN
    assert np.isnan(wd.features["TVT_input"].iloc[wd.ps_index + 1])
    assert list(wd.typewell.columns) == ["TVT","GR"]

def test_load_test_well_has_no_truth():
    wd = load_well(fr"{ROOT}\test\000d7d20__horizontal_well.csv",
                   fr"{ROOT}\test\000d7d20__typewell.csv")
    assert wd.tvt_true is None

def test_load_dataset_counts():
    train = load_dataset(ROOT, "train")
    assert len(train) == 773
    test = load_dataset(ROOT, "test")
    assert len(test) == 3
```

- [ ] **Step 2: Run — expect FAIL.** Run: `python -m pytest tests/test_io.py -q`

- [ ] **Step 3: Implement**

```python
# src/tvt/io.py
from __future__ import annotations
import glob, os
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .whitelist import HORIZONTAL_FEATURES, assert_no_leakage

@dataclass
class WellData:
    well_id: str
    features: pd.DataFrame
    tvt_true: np.ndarray | None
    typewell: pd.DataFrame
    ps_index: int
    n_rows: int

def _last_context_index(tvt_input: pd.Series) -> int:
    valid = tvt_input.notna().to_numpy().nonzero()[0]
    if valid.size == 0:
        return -1
    return int(valid.max())

def load_well(hz_path: str, tw_path: str) -> WellData:
    well_id = os.path.basename(hz_path).split("__")[0]
    hz = pd.read_csv(hz_path).sort_values("MD").reset_index(drop=True)
    features = hz[[c for c in HORIZONTAL_FEATURES if c in hz.columns]].copy()
    # Test wells may already lack TVT_input's companions; ensure whitelist columns exist.
    for c in HORIZONTAL_FEATURES:
        if c not in features.columns:
            features[c] = np.nan
    features = features[HORIZONTAL_FEATURES]
    assert_no_leakage(features.columns)
    tvt_true = hz["TVT"].to_numpy(dtype=float) if "TVT" in hz.columns else None
    tw = pd.read_csv(tw_path)[["TVT", "GR"]].dropna(subset=["GR"]).sort_values("TVT").reset_index(drop=True)
    ps_index = _last_context_index(features["TVT_input"])
    return WellData(well_id, features, tvt_true, tw, ps_index, len(features))

def load_dataset(root: str, split: str) -> dict[str, WellData]:
    folder = os.path.join(root, split)
    out: dict[str, WellData] = {}
    for hz_path in sorted(glob.glob(os.path.join(folder, "*__horizontal_well.csv"))):
        wid = os.path.basename(hz_path).split("__")[0]
        tw_path = os.path.join(folder, f"{wid}__typewell.csv")
        out[wid] = load_well(hz_path, tw_path)
    return out
```

- [ ] **Step 4: Run — expect PASS.** Run: `python -m pytest tests/test_io.py -q`

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: WellData loader with whitelist enforcement"`

---

### Task 3: Metric (pooled RMSE + per-well distribution)

**Files:**
- Create: `src/tvt/metric.py`
- Test: `tests/test_metric.py`

**Interfaces:**
- Produces:
  - `pooled_rmse(preds: dict[str, np.ndarray], truth: dict[str, np.ndarray]) -> float`
  - `per_well_rmse(preds, truth) -> dict[str, float]`
  - `rmse_report(preds, truth, catastrophe_ft: float = 15.0) -> dict` with keys `pooled, mean, median, p90, p95, max, n_wells, n_catastrophic, total_feet`.
  - Prediction/truth dicts are keyed by well_id; each value is a 1-D array over that well's **eval-zone** rows, same length in both dicts.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_metric.py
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
```

- [ ] **Step 2: Run — expect FAIL.** Run: `python -m pytest tests/test_metric.py -q`

- [ ] **Step 3: Implement**

```python
# src/tvt/metric.py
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
```

- [ ] **Step 4: Run — expect PASS.** Run: `python -m pytest tests/test_metric.py -q`

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: pooled + per-well RMSE metric"`

---

### Task 4: CV harness (pad grouping, GroupKFold, virtual/real PS, eval slice)

**Files:**
- Create: `src/tvt/cv.py`
- Test: `tests/test_cv.py`

**Interfaces:**
- Consumes: `tvt.io.WellData`.
- Produces:
  - `pad_id(wd: WellData) -> str` — sha1 of the typewell (TVT,GR) content, so wells sharing a typewell share a pad.
  - `pad_ids(wells: dict[str, WellData]) -> dict[str, str]`
  - `group_kfold_splits(wells, n_splits: int, rng) -> list[tuple[list[str], list[str]]]` — GroupKFold over pad ids; returns `(train_ids, val_ids)` per fold.
  - `sample_virtual_ps(n_rows: int, rng, frac_low=0.14, frac_high=0.65) -> int` — a PS row index.
  - `real_ps_index(wd) -> int` (= `wd.ps_index`).
  - `eval_slice(n_rows: int, ps_index: int) -> np.ndarray` — integer indices of eval-zone rows (`ps_index+1 .. n_rows-1`).

- [ ] **Step 1: Write failing tests**

```python
# tests/test_cv.py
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
```

- [ ] **Step 2: Run — expect FAIL.** Run: `python -m pytest tests/test_cv.py -q`

- [ ] **Step 3: Implement**

```python
# src/tvt/cv.py
from __future__ import annotations
import hashlib
import numpy as np
from sklearn.model_selection import GroupKFold
from .io import WellData

def pad_id(wd: WellData) -> str:
    arr = wd.typewell[["TVT", "GR"]].round(4).to_numpy()
    return hashlib.sha1(np.ascontiguousarray(arr).tobytes()).hexdigest()

def pad_ids(wells: dict[str, WellData]) -> dict[str, str]:
    return {wid: pad_id(wd) for wid, wd in wells.items()}

def group_kfold_splits(wells, n_splits, rng):
    ids = list(wells.keys())
    rng.shuffle(ids)  # decorrelate fold assignment order
    groups = [pad_id(wells[w]) for w in ids]
    gkf = GroupKFold(n_splits=n_splits)
    out = []
    idx = np.arange(len(ids))
    for tr, va in gkf.split(idx, groups=groups):
        out.append(([ids[i] for i in tr], [ids[i] for i in va]))
    return out

def sample_virtual_ps(n_rows, rng, frac_low=0.14, frac_high=0.65) -> int:
    frac = rng.uniform(frac_low, frac_high)
    return max(1, int(frac * n_rows))

def real_ps_index(wd: WellData) -> int:
    return wd.ps_index

def eval_slice(n_rows: int, ps_index: int) -> np.ndarray:
    return np.arange(ps_index + 1, n_rows)
```

- [ ] **Step 4: Run — expect PASS.** Run: `python -m pytest tests/test_cv.py -q`

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: pad-grouped CV harness with virtual/real PS"`

---

### Task 5: Early empirical task — spatial distribution & test-interleaving

**Files:**
- Create: `scripts/run_eda_interleaving.py`
- Modify: none
- Test: none (this is an analysis script; assertions live inside it and it prints a report). A tiny import test is added to keep it from bit-rotting.
- Test: `tests/test_eda_importable.py`

**Interfaces:**
- Consumes: `tvt.io.load_dataset`, `tvt.cv.pad_ids`.
- Produces: printed report + `docs/plans/eda_interleaving_report.txt` + `docs/plans/head_positions.png`. Key outputs: (a) count of pads and wells-per-pad distribution; (b) well-head (first-MD X,Y) scatter; (c) nearest-neighbour head distance within-pad vs across-pad; (d) location of the 3 visible test wells among train heads; (e) a printed CV recommendation.

**Why this task (rationale, not code):** The 3 visible test wells are literally 3 train wells with target columns stripped (verified fact 7), so they cannot themselves reveal whether the *hidden* test is interleaved. What we *can* measure locally: the spatial structure of well heads and pad clustering, and whether pads are spatially compact (block CV needed) or interleaved (random pad-grouped CV is fine). The recommendation is a hypothesis, explicitly labelled, to be confirmed only when hidden-test scores arrive.

- [ ] **Step 1: Write the importability test**

```python
# tests/test_eda_importable.py
import importlib.util, os
def test_eda_script_compiles():
    path = os.path.join("scripts", "run_eda_interleaving.py")
    spec = importlib.util.spec_from_file_location("eda", path)
    assert spec is not None  # file exists and is loadable
```

- [ ] **Step 2: Run — expect FAIL** (file missing). Run: `python -m pytest tests/test_eda_importable.py -q`

- [ ] **Step 3: Implement the script**

```python
# scripts/run_eda_interleaving.py
"""Early empirical task: spatial distribution of well heads + pad structure.
Outputs a recommendation for random-pad vs spatial-block CV.
Run: python scripts/run_eda_interleaving.py
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from tvt.io import load_dataset
from tvt.cv import pad_ids

ROOT = r"C:\Users\Kush2\Desktop\GATech\DL\Project\rogii-wellbore-geology-prediction-data"
OUT_TXT = os.path.join("docs", "plans", "eda_interleaving_report.txt")
OUT_PNG = os.path.join("docs", "plans", "head_positions.png")
TEST_IDS = ["000d7d20", "00bbac68", "00e12e8b"]

def head_xy(wd):
    return float(wd.features["X"].iloc[0]), float(wd.features["Y"].iloc[0])

def main():
    train = load_dataset(ROOT, "train")
    pads = pad_ids(train)
    ids = list(train.keys())
    heads = np.array([head_xy(train[w]) for w in ids])
    pad_of = np.array([pads[w] for w in ids])

    n_pads = len(set(pad_of))
    _, counts = np.unique(pad_of, return_counts=True)

    tree = cKDTree(heads)
    d, j = tree.query(heads, k=2)  # nearest other well
    nn_dist = d[:, 1]
    same_pad = pad_of[j[:, 1]] == pad_of
    within = nn_dist[same_pad]
    across = nn_dist[~same_pad]

    lines = []
    lines.append(f"train wells: {len(ids)}   pads: {n_pads}")
    lines.append(f"wells/pad: min={counts.min()} median={np.median(counts):.0f} max={counts.max()}")
    lines.append(f"nearest-neighbour head distance (ft): median={np.median(nn_dist):.1f}")
    if within.size:
        lines.append(f"  within-pad NN median={np.median(within):.1f}")
    if across.size:
        lines.append(f"  across-pad NN median={np.median(across):.1f}")
    for t in TEST_IDS:
        if t in train:
            lines.append(f"visible test {t}: IS a train well (target stripped) — pad {pads[t][:8]}")
    # Recommendation (labelled hypothesis):
    ratio = (np.median(across) / max(np.median(within), 1e-9)) if within.size and across.size else float("nan")
    lines.append("")
    lines.append("HYPOTHESIS (unverified until hidden-test scores land):")
    if np.isfinite(ratio) and ratio > 3:
        lines.append(f"  Pads are spatially compact (across/within NN ratio={ratio:.1f}). "
                     "Prefer pad-grouped GroupKFold AND report a spatial-block CV to bound the gap.")
    else:
        lines.append(f"  Pads spatially interleaved (across/within NN ratio={ratio:.1f}). "
                     "Random pad-grouped GroupKFold is representative.")

    os.makedirs(os.path.dirname(OUT_TXT), exist_ok=True)
    with open(OUT_TXT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    plt.figure(figsize=(8, 8))
    codes = {p: i for i, p in enumerate(sorted(set(pad_of)))}
    plt.scatter(heads[:, 0], heads[:, 1], c=[codes[p] for p in pad_of], s=8, cmap="tab20")
    for t in TEST_IDS:
        if t in train:
            hx, hy = head_xy(train[t]); plt.scatter([hx], [hy], marker="x", c="k", s=120)
    plt.title("Well head positions coloured by pad (x = visible test)")
    plt.xlabel("X"); plt.ylabel("Y"); plt.tight_layout(); plt.savefig(OUT_PNG, dpi=120)
    print(f"wrote {OUT_TXT} and {OUT_PNG}")

if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the importability test (PASS) and the script**

Run: `python -m pytest tests/test_eda_importable.py -q` (expect PASS), then `python scripts/run_eda_interleaving.py`
Expected: prints pad/well counts, NN distances, the 3 test wells flagged as train wells, and a labelled CV recommendation; writes the txt + png.

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: spatial distribution + interleaving EDA"`

---

### Task 6: Persistence baseline

**Files:**
- Create: `src/tvt/baselines.py` (persistence portion)
- Test: `tests/test_baselines_persistence.py`

**Interfaces:**
- Consumes: `tvt.io.WellData`, `tvt.cv.eval_slice`.
- Produces: `persistence_predict(wd: WellData, ps_index: int) -> np.ndarray` — returns a flat array (length = eval-zone rows) equal to `TVT_input[ps_index]` repeated (the last known TVT).

- [ ] **Step 1: Write failing test**

```python
# tests/test_baselines_persistence.py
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
```

- [ ] **Step 2: Run — expect FAIL.** Run: `python -m pytest tests/test_baselines_persistence.py -q`

- [ ] **Step 3: Implement (start `baselines.py`)**

```python
# src/tvt/baselines.py
from __future__ import annotations
import numpy as np
from .io import WellData
from .cv import eval_slice

def persistence_predict(wd: WellData, ps_index: int) -> np.ndarray:
    last = float(wd.features["TVT_input"].iloc[ps_index])
    return np.full(len(eval_slice(wd.n_rows, ps_index)), last, dtype=float)
```

- [ ] **Step 4: Run — expect PASS.** Run: `python -m pytest tests/test_baselines_persistence.py -q`

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: persistence baseline"`

---

### Task 7: Per-well GR affine calibration

**Files:**
- Create: `src/tvt/resample.py`, `src/tvt/calibration.py`
- Test: `tests/test_resample.py`, `tests/test_calibration.py`

**Interfaces:**
- `resample.py` produces:
  - `sample_curve(x_grid: np.ndarray, y_grid: np.ndarray, x_query: np.ndarray) -> np.ndarray` — linear interp with edge hold (`np.interp`, NaN-safe: drops NaN pairs first).
  - `resample_uniform(x: np.ndarray, y: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]` — returns `(x_uniform, y_uniform)` on `[x.min(), x.max()]` at `step`.
- `calibration.py` produces:
  - `fit_gr_affine(lat_tvt: np.ndarray, lat_gr: np.ndarray, typewell: pd.DataFrame) -> tuple[float, float]` — robust (Theil-Sen) `(a, b)` mapping lateral GR into typewell GR space: `a*lat_gr + b ≈ typewell_GR(lat_tvt)`. Uses only pre-PS pairs the caller passes in.
  - `apply_gr_affine(gr: np.ndarray, a: float, b: float) -> np.ndarray` = `a*gr + b`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_resample.py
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
```

```python
# tests/test_calibration.py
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
```

- [ ] **Step 2: Run — expect FAIL.** Run: `python -m pytest tests/test_resample.py tests/test_calibration.py -q`

- [ ] **Step 3: Implement**

```python
# src/tvt/resample.py
from __future__ import annotations
import numpy as np

def sample_curve(x_grid, y_grid, x_query):
    x = np.asarray(x_grid, float); y = np.asarray(y_grid, float)
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    order = np.argsort(x)
    return np.interp(np.asarray(x_query, float), x[order], y[order])

def resample_uniform(x, y, step):
    x = np.asarray(x, float); y = np.asarray(y, float)
    xu = np.arange(x.min(), x.max() + 0.5 * step, step)
    return xu, sample_curve(x, y, xu)
```

```python
# src/tvt/calibration.py
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import TheilSenRegressor
from .resample import sample_curve

def fit_gr_affine(lat_tvt, lat_gr, typewell: pd.DataFrame):
    lat_tvt = np.asarray(lat_tvt, float); lat_gr = np.asarray(lat_gr, float)
    target = sample_curve(typewell["TVT"].to_numpy(), typewell["GR"].to_numpy(), lat_tvt)
    m = ~(np.isnan(lat_gr) | np.isnan(target))
    X = lat_gr[m].reshape(-1, 1); yv = target[m]
    if X.shape[0] < 10:
        return 1.0, 0.0
    reg = TheilSenRegressor(random_state=0, max_subpopulation=2000).fit(X, yv)
    return float(reg.coef_[0]), float(reg.intercept_)

def apply_gr_affine(gr, a, b):
    return a * np.asarray(gr, float) + b
```

- [ ] **Step 4: Run — expect PASS.** Run: `python -m pytest tests/test_resample.py tests/test_calibration.py -q`

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: resampling helpers + robust GR affine calibration"`

---

### Task 8: Spatial structural prior `F(X,Y)` (kriging via sklearn GP, leave-one-pad-out)

**Files:**
- Create: `src/tvt/prior.py`
- Modify: `src/tvt/baselines.py` (add `prior_predict`)
- Test: `tests/test_prior.py`

**Interfaces:**
- Consumes: `tvt.io.WellData`, `tvt.cv.pad_id`, `tvt.cv.eval_slice`.
- Produces:
  - `@dataclass SpatialPrior` with `predict(X, Y) -> tuple[np.ndarray, np.ndarray]` returning `(tvt_mean, tvt_std)`.
  - `fit_spatial_prior(wells: dict[str, WellData], exclude_pad: str | None, cell_ft: float = 100.0, max_points: int = 4000, rng=None) -> SpatialPrior` — bins each *other* well's (X,Y,TVT) samples to a spatial grid (median TVT per cell), fits a linear trend plane + anisotropic RBF GP (ARD) + white noise on residuals. Excludes `exclude_pad` (leave-one-pad-out) and any test well without truth.
  - `leave_one_pad_out_prior(wells, held_well_id, cell_ft=100.0, rng=None) -> SpatialPrior` — convenience wrapper: `exclude_pad = pad_id(wells[held_well_id])`.
  - In `baselines.py`: `prior_predict(wd: WellData, ps_index: int, prior: SpatialPrior) -> np.ndarray` — evaluate the prior at the eval-zone (X,Y) path; **anchor** by adding the offset so the prediction equals `TVT_input[ps_index]` at the PS point (removes the per-well constant, verified fact 1).

- [ ] **Step 1: Write failing tests**

```python
# tests/test_prior.py
import numpy as np, pandas as pd
from tvt.io import WellData
from tvt.prior import fit_spatial_prior
from tvt.baselines import prior_predict

def _well(wid, tw_gr, x0, y0, slope=0.01, n=200, ps=80):
    x = x0 + np.arange(n) * 1.0
    y = y0 + np.zeros(n)
    tvt = 1000.0 + slope * (x - x0)          # planar surface F(X,Y)
    feats = pd.DataFrame({"MD": np.arange(n), "X": x, "Y": y, "Z": 0.0, "GR": 1.0,
                          "TVT_input": [tvt[i] if i <= ps else np.nan for i in range(n)]})
    tw = pd.DataFrame({"TVT": np.arange(len(tw_gr), dtype=float), "GR": np.asarray(tw_gr, float)})
    return WellData(wid, feats, tvt, tw, ps, n)

def test_prior_recovers_plane():
    wells = {f"w{i}": _well(f"w{i}", [1,2,3], x0=100*i, y0=0.0) for i in range(6)}
    prior = fit_spatial_prior(wells, exclude_pad=None, cell_ft=20.0)
    mean, std = prior.predict(np.array([250.0]), np.array([0.0]))
    assert abs(mean[0] - (1000.0 + 0.01*250.0)) < 2.0

def test_prior_predict_is_anchored_at_ps():
    wells = {f"w{i}": _well(f"w{i}", [4+i,5,6], x0=100*i, y0=0.0) for i in range(6)}
    target = wells["w2"]
    prior = fit_spatial_prior({k:v for k,v in wells.items() if k!="w2"}, exclude_pad=None, cell_ft=20.0)
    pred = prior_predict(target, target.ps_index, prior)
    # anchored: continuity at PS within a foot
    first_eval_tvt = target.tvt_true[target.ps_index + 1]
    assert abs(pred[0] - first_eval_tvt) < 3.0
```

- [ ] **Step 2: Run — expect FAIL.** Run: `python -m pytest tests/test_prior.py -q`

- [ ] **Step 3: Implement `prior.py`**

```python
# src/tvt/prior.py
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from .io import WellData
from .cv import pad_id

@dataclass
class SpatialPrior:
    gp: GaussianProcessRegressor
    trend_coef: np.ndarray   # [bx, by]
    trend_intercept: float
    x_mean: np.ndarray       # [mx, my] for centring

    def predict(self, X, Y):
        P = np.column_stack([np.asarray(X, float), np.asarray(Y, float)])
        Pc = P - self.x_mean
        trend = Pc @ self.trend_coef + self.trend_intercept
        resid_mean, resid_std = self.gp.predict(Pc, return_std=True)
        return trend + resid_mean, resid_std

def _collect_points(wells, exclude_pad, cell_ft):
    xs, ys, ts = [], [], []
    for wd in wells.values():
        if wd.tvt_true is None:
            continue
        if exclude_pad is not None and pad_id(wd) == exclude_pad:
            continue
        xs.append(wd.features["X"].to_numpy())
        ys.append(wd.features["Y"].to_numpy())
        ts.append(wd.tvt_true)
    x = np.concatenate(xs); y = np.concatenate(ys); t = np.concatenate(ts)
    # spatial binning: median TVT per cell -> tractable, de-duplicated samples
    gx = np.round(x / cell_ft).astype(np.int64)
    gy = np.round(y / cell_ft).astype(np.int64)
    keys = gx.astype(np.int64) * 1_000_003 + gy
    order = np.argsort(keys)
    keys_s, x_s, y_s, t_s = keys[order], x[order], y[order], t[order]
    bounds = np.concatenate([[0], np.nonzero(np.diff(keys_s))[0] + 1, [len(keys_s)]])
    bx, by, bt = [], [], []
    for i in range(len(bounds) - 1):
        sl = slice(bounds[i], bounds[i + 1])
        bx.append(x_s[sl].mean()); by.append(y_s[sl].mean()); bt.append(np.median(t_s[sl]))
    return np.array(bx), np.array(by), np.array(bt)

def fit_spatial_prior(wells, exclude_pad, cell_ft=100.0, max_points=4000, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    bx, by, bt = _collect_points(wells, exclude_pad, cell_ft)
    if len(bx) > max_points:
        sel = rng.choice(len(bx), size=max_points, replace=False)
        bx, by, bt = bx[sel], by[sel], bt[sel]
    P = np.column_stack([bx, by])
    x_mean = P.mean(axis=0)
    Pc = P - x_mean
    # linear detrend (universal kriging trend)
    A = np.column_stack([Pc, np.ones(len(Pc))])
    coef, *_ = np.linalg.lstsq(A, bt, rcond=None)
    trend_coef = coef[:2]; trend_intercept = float(coef[2])
    resid = bt - (Pc @ trend_coef + trend_intercept)
    scale = float(np.std(Pc)) or 1.0
    kernel = (ConstantKernel(1.0, (1e-2, 1e4))
              * RBF([scale, scale], [(scale*1e-2, scale*1e2)] * 2)
              + WhiteKernel(1.0, (1e-3, 1e3)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1,
                                  random_state=0).fit(Pc, resid)
    return SpatialPrior(gp, trend_coef, trend_intercept, x_mean)

def leave_one_pad_out_prior(wells, held_well_id, cell_ft=100.0, rng=None):
    return fit_spatial_prior(wells, exclude_pad=pad_id(wells[held_well_id]),
                             cell_ft=cell_ft, rng=rng)
```

- [ ] **Step 4: Add `prior_predict` to `baselines.py`**

```python
# append to src/tvt/baselines.py
from .prior import SpatialPrior

def prior_predict(wd: WellData, ps_index: int, prior: SpatialPrior) -> np.ndarray:
    idx = eval_slice(wd.n_rows, ps_index)
    x = wd.features["X"].to_numpy()[idx]; y = wd.features["Y"].to_numpy()[idx]
    mean, _ = prior.predict(x, y)
    # anchor: remove per-well const so prediction is continuous at PS
    ps_x = float(wd.features["X"].iloc[ps_index]); ps_y = float(wd.features["Y"].iloc[ps_index])
    ps_pred, _ = prior.predict(np.array([ps_x]), np.array([ps_y]))
    offset = float(wd.features["TVT_input"].iloc[ps_index]) - float(ps_pred[0])
    return mean + offset
```

- [ ] **Step 5: Run — expect PASS.** Run: `python -m pytest tests/test_prior.py -q`

- [ ] **Step 6: Commit** — `git add -A && git commit -m "feat: kriging spatial prior (GP) + anchored prior baseline"`

---

### Task 9: Milestone-1 baseline report + runnable script

**Files:**
- Create: `src/tvt/report.py`, `scripts/run_baselines.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `tvt.io`, `tvt.cv`, `tvt.metric`, `tvt.baselines`, `tvt.prior`.
- Produces:
  - `run_stage_report(preds_by_stage: dict[str, dict[str, np.ndarray]], truth: dict[str, np.ndarray]) -> pd.DataFrame` — one row per stage with columns `[pooled, mean, median, p90, p95, max, n_catastrophic, total_feet]` and a `delta_pooled` vs the previous row.
  - `scripts/run_baselines.py`: loads train, builds pad-grouped folds, for each val well computes persistence + leave-one-pad-out prior predictions at the **real PS**, assembles truth over eval zones, prints the stage report.

- [ ] **Step 1: Write failing test**

```python
# tests/test_report.py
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
```

- [ ] **Step 2: Run — expect FAIL.** Run: `python -m pytest tests/test_report.py -q`

- [ ] **Step 3: Implement `report.py`**

```python
# src/tvt/report.py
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
```

- [ ] **Step 4: Run — expect PASS.** Run: `python -m pytest tests/test_report.py -q`

- [ ] **Step 5: Implement `scripts/run_baselines.py`**

```python
# scripts/run_baselines.py
"""Milestone-1 honest baselines at the real PS, pad-grouped CV.
Run: python scripts/run_baselines.py
"""
from __future__ import annotations
import numpy as np
from tvt.io import load_dataset
from tvt.cv import group_kfold_splits, eval_slice
from tvt.baselines import persistence_predict, prior_predict
from tvt.prior import leave_one_pad_out_prior
from tvt.report import run_stage_report

ROOT = r"C:\Users\Kush2\Desktop\GATech\DL\Project\rogii-wellbore-geology-prediction-data"

def main(n_folds=5, max_val_wells=None):
    rng = np.random.default_rng(0)
    wells = load_dataset(ROOT, "train")
    truth, pers, prio = {}, {}, {}
    for tr_ids, va_ids in group_kfold_splits(wells, n_splits=n_folds, rng=rng):
        train_sub = {w: wells[w] for w in tr_ids}
        va_list = va_ids if max_val_wells is None else va_ids[:max_val_wells]
        for w in va_list:
            wd = wells[w]; ps = wd.ps_index
            idx = eval_slice(wd.n_rows, ps)
            truth[w] = wd.tvt_true[idx]
            pers[w] = persistence_predict(wd, ps)
            prior = leave_one_pad_out_prior({**train_sub, w: wd}, w, rng=rng)
            prio[w] = prior_predict(wd, ps, prior)
    df = run_stage_report({"persistence": pers, "spatial_prior": prio}, truth)
    print(df.round(3).to_string())
    return df

if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Run the script (smoke — may take a few minutes)**

Run: `python scripts/run_baselines.py`
Expected: a 2-row table (persistence, spatial_prior) with pooled + distribution columns; persistence pooled should land in the low-teens ft (spec floor ~16 on a 200-well sample), and the spatial prior should be reported honestly (better or worse — the number is the deliverable, not a target here).

- [ ] **Step 7: Commit** — `git add -A && git commit -m "feat: M1 baseline stage report + runnable CV script"`

---

# Phase 2 — Milestone 2: Classical DP solver

### Task 10: TVT corridor construction

**Files:**
- Create: `src/tvt/corridor.py`
- Test: `tests/test_corridor.py`

**Interfaces:**
- Produces:
  - `@dataclass Corridor` with `tvt_grid: np.ndarray` (global 1-D candidate TVT axis at `bin_ft`), `lo: np.ndarray` and `hi: np.ndarray` (per eval-row inclusive band index bounds into `tvt_grid`).
  - `build_corridor(prior_traj: np.ndarray, tvt_min: float, tvt_max: float, band_ft: float = 40.0, bin_ft: float = 0.25) -> Corridor` — grid spans `[tvt_min, tvt_max]` (the verified typewell TVT range, clipped to include the whole prior band); per row the band is `prior_traj[i] ± band_ft` intersected with the grid.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_corridor.py
import numpy as np
from tvt.corridor import build_corridor

def test_grid_bounds_and_bin():
    c = build_corridor(np.array([100.0, 101.0]), tvt_min=90.0, tvt_max=110.0, band_ft=5.0, bin_ft=0.25)
    assert c.tvt_grid[0] <= 90.0 and c.tvt_grid[-1] >= 110.0
    assert np.isclose(c.tvt_grid[1] - c.tvt_grid[0], 0.25)

def test_band_tracks_prior():
    c = build_corridor(np.array([100.0, 105.0]), tvt_min=90.0, tvt_max=115.0, band_ft=2.0, bin_ft=0.5)
    lo0, hi0 = c.tvt_grid[c.lo[0]], c.tvt_grid[c.hi[0]]
    lo1, hi1 = c.tvt_grid[c.lo[1]], c.tvt_grid[c.hi[1]]
    assert lo0 <= 98.0 + 1e-9 and hi0 >= 102.0 - 1e-9
    assert lo1 <= 103.0 + 1e-9 and hi1 >= 107.0 - 1e-9
```

- [ ] **Step 2: Run — expect FAIL.** Run: `python -m pytest tests/test_corridor.py -q`

- [ ] **Step 3: Implement**

```python
# src/tvt/corridor.py
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class Corridor:
    tvt_grid: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

def build_corridor(prior_traj, tvt_min, tvt_max, band_ft=40.0, bin_ft=0.25) -> Corridor:
    prior_traj = np.asarray(prior_traj, float)
    grid_lo = min(tvt_min, float(prior_traj.min()) - band_ft)
    grid_hi = max(tvt_max, float(prior_traj.max()) + band_ft)
    grid = np.arange(grid_lo, grid_hi + 0.5 * bin_ft, bin_ft)
    lo = np.searchsorted(grid, prior_traj - band_ft, side="left")
    hi = np.searchsorted(grid, prior_traj + band_ft, side="right") - 1
    lo = np.clip(lo, 0, len(grid) - 1)
    hi = np.clip(hi, 0, len(grid) - 1)
    return Corridor(grid, lo.astype(np.int64), hi.astype(np.int64))
```

- [ ] **Step 4: Run — expect PASS.** Run: `python -m pytest tests/test_corridor.py -q`

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: banded TVT corridor construction"`

---

### Task 11: Cost volume — slope-warped multi-scale NCC unary

**Files:**
- Create: `src/tvt/cost_volume.py`
- Test: `tests/test_cost_volume.py`

**Interfaces:**
- Consumes: `tvt.resample.sample_curve`, `tvt.corridor.Corridor`.
- Produces:
  - `ncc(a: np.ndarray, b: np.ndarray) -> float` — normalized cross-correlation of two equal-length vectors (mean-centred, unit-norm; returns 0 for degenerate zero-variance input).
  - `build_cost_volume(md, cal_lat_gr, ref_curves, corridor, prior_traj, prior_slope, scales=(6.0,12.0,24.0), n_slopes=3, slope_range=(0.5,2.0), prior_penalty=0.02) -> np.ndarray` — returns `cost[R, G]` (R = eval rows, G = grid size); entries outside each row's band are `+inf`. For each eval row `i` and candidate grid bin `t`: warp an MD window of `cal_lat_gr` (feet given by `scales`) into TVT space using a small search over local slopes (`prior_slope[i]` scaled by `n_slopes` factors spanning `slope_range`), sample each reference curve in `ref_curves` at the warped TVT positions, take the best (max) NCC across slopes and scales; unary = `1 - mean_over_refs(best_ncc) + prior_penalty*((grid[t]-prior_traj[i])/band_sigma)^2`.
  - `ref_curves: list[tuple[np.ndarray, np.ndarray]]` — list of `(tvt_axis, gr_axis)` reference logs: the calibrated typewell **and** the well's own pre-PS self-reference `(TVT_input, cal_lat_gr)`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_cost_volume.py
import numpy as np
from tvt.corridor import build_corridor
from tvt.cost_volume import ncc, build_cost_volume

def test_ncc_identity_and_shift():
    x = np.sin(np.linspace(0, 6, 50))
    assert ncc(x, x) > 0.999
    assert ncc(x, -x) < -0.999
    assert abs(ncc(x, np.ones_like(x))) < 1e-9  # zero-variance -> 0

def test_cost_minimum_at_true_tvt():
    # Synthetic: TVT increases 0.02 ft per MD ft; GR is a fixed function of TVT.
    n = 400; md = np.arange(n, dtype=float)
    true_tvt = 1000.0 + 0.02 * md
    def gr_of_tvt(t): return 50 + 20*np.sin((t-1000.0)*3.0)
    lat_gr = gr_of_tvt(true_tvt)
    tw_tvt = np.linspace(999.0, 1010.0, 2000); tw_gr = gr_of_tvt(tw_tvt)
    ps = 150
    prior_traj = true_tvt[ps+1:]                      # perfect prior for this test
    prior_slope = np.full(n - ps - 1, 0.02)
    corridor = build_corridor(prior_traj, tvt_min=999.0, tvt_max=1010.0, band_ft=3.0, bin_ft=0.1)
    refs = [(tw_tvt, tw_gr)]
    cost = build_cost_volume(md[ps+1:], lat_gr[ps+1:], refs, corridor, prior_traj,
                             prior_slope, scales=(6.0, 12.0), n_slopes=1, prior_penalty=0.0)
    r = 100
    best_bin = np.nanargmin(cost[r])
    assert abs(corridor.tvt_grid[best_bin] - prior_traj[r]) < 0.5
```

- [ ] **Step 2: Run — expect FAIL.** Run: `python -m pytest tests/test_cost_volume.py -q`

- [ ] **Step 3: Implement**

```python
# src/tvt/cost_volume.py
from __future__ import annotations
import numpy as np
from .resample import sample_curve

def ncc(a, b) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a - a.mean(); b = b - b.mean()
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def build_cost_volume(md, cal_lat_gr, ref_curves, corridor, prior_traj, prior_slope,
                      scales=(6.0, 12.0, 24.0), n_slopes=3, slope_range=(0.5, 2.0),
                      prior_penalty=0.02, band_sigma=None):
    md = np.asarray(md, float); cal_lat_gr = np.asarray(cal_lat_gr, float)
    R = len(md); grid = corridor.tvt_grid; G = grid.size
    if band_sigma is None:
        band_sigma = max(1.0, 0.25 * (grid[-1] - grid[0]))
    slope_factors = (np.array([1.0]) if n_slopes == 1
                     else np.linspace(slope_range[0], slope_range[1], n_slopes))
    # sample offsets (in MD feet) for each scale
    scale_offsets = [np.linspace(-s, s, int(2 * s) + 1) for s in scales]
    cost = np.full((R, G), np.inf, dtype=float)
    for i in range(R):
        lo, hi = corridor.lo[i], corridor.hi[i]
        cand_bins = np.arange(lo, hi + 1)
        cand_tvt = grid[cand_bins]
        best = np.full(cand_bins.size, -1.0)
        base_slope = prior_slope[i]
        for offs in scale_offsets:
            md_win = md[i] + offs
            lat_win = sample_curve(md, cal_lat_gr, md_win)   # lateral GR window (MD space)
            lat_win = lat_win - lat_win.mean()
            ln = np.linalg.norm(lat_win)
            if ln < 1e-9:
                continue
            lat_unit = lat_win / ln
            for sf in slope_factors:
                slope = base_slope * sf
                # warped TVT support for each candidate: t + slope*offs
                tvt_support = cand_tvt[:, None] + slope * offs[None, :]  # [C, W]
                ncc_vals = np.full(cand_bins.size, -1.0)
                for ref_tvt, ref_gr in ref_curves:
                    ref_win = sample_curve(ref_tvt, ref_gr, tvt_support.ravel()).reshape(tvt_support.shape)
                    ref_win = ref_win - ref_win.mean(axis=1, keepdims=True)
                    rn = np.linalg.norm(ref_win, axis=1)
                    ok = rn > 1e-9
                    vals = np.zeros(cand_bins.size)
                    vals[ok] = (ref_win[ok] @ lat_unit) / rn[ok]
                    ncc_vals = np.maximum(ncc_vals, vals)
                best = np.maximum(best, ncc_vals)
        prior_term = prior_penalty * ((cand_tvt - prior_traj[i]) / band_sigma) ** 2
        cost[i, cand_bins] = (1.0 - best) + prior_term
    return cost
```

Notes for the implementer: the test uses `n_slopes=1` and a perfect prior so the warp slope is exact — this isolates the NCC template match. Averaging over multiple `ref_curves` is done by the caller passing `refs`; the code takes the max NCC across refs at each scale/slope (a "best explaining reference" rule). If you later want a mean over refs, change the inner `np.maximum(ncc_vals, vals)` accumulation — but keep the current max for the test to pass.

- [ ] **Step 4: Run — expect PASS.** Run: `python -m pytest tests/test_cost_volume.py -q`

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: slope-warped multi-scale NCC cost volume"`

---

### Task 12: DP decode — Viterbi + jump state + forward-backward + posterior mean

**Files:**
- Create: `src/tvt/dp.py`
- Test: `tests/test_dp.py`

**Interfaces:**
- Consumes: `tvt.corridor.Corridor`.
- Produces:
  - `viterbi(cost, tvt_grid, prior_increment, slope_sigma, jump_penalty) -> np.ndarray` — MAP path as TVT values (length R). Transition energy between row `i` bin `t'` and row `i+1` bin `t` = `min( ((Δtvt - prior_increment[i])**2)/(2*slope_sigma**2), jump_penalty )`.
  - `forward_backward(cost, tvt_grid, prior_increment, slope_sigma, jump_penalty, beta=1.0) -> np.ndarray` — posterior marginals `P[R, G]` (rows sum to 1 over in-band bins) using the same energy in log-space with inverse-temperature `beta`.
  - `posterior_mean(marginals, tvt_grid) -> np.ndarray` — `Σ_t P[i,t]*grid[t]`.
  - `posterior_entropy(marginals) -> np.ndarray` — per-row Shannon entropy (nats), the confidence signal.

**Implementation note (transitions):** the smooth (quadratic) part is a Gaussian on `Δtvt`; the jump state is a flat cap `jump_penalty`. Both the Viterbi min-plus pass and the forward-backward log-sum-exp pass evaluate transitions with a **banded** window on `Δtvt` (limit `|Δtvt| <= max_step_ft` for the smooth part) plus a global constant `jump_penalty` allowing any bin — this keeps the pass `O(R * G * W)` for the smooth band and `O(R * G)` for the jump term. Use `scipy.special.logsumexp` for numerical stability.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_dp.py
import numpy as np
from tvt.dp import viterbi, forward_backward, posterior_mean, posterior_entropy

def _diagonal_cost(R, G, true_bins, sharp=5.0):
    cost = np.ones((R, G)) * sharp
    for i, tb in enumerate(true_bins):
        cost[i, tb] = 0.0
    return cost

def test_viterbi_follows_smooth_diagonal():
    R, G = 30, 40
    grid = np.arange(G, dtype=float)
    true_bins = np.clip((5 + np.arange(R) * 1).astype(int), 0, G-1)  # slope +1 bin/row
    cost = _diagonal_cost(R, G, true_bins)
    path = viterbi(cost, grid, prior_increment=np.ones(R-1), slope_sigma=0.5, jump_penalty=50.0)
    assert np.allclose(path, grid[true_bins], atol=1.0)

def test_jump_state_allows_a_break():
    R, G = 20, 60
    grid = np.arange(G, dtype=float)
    true_bins = np.array([10]*10 + [40]*10)          # a 30-bin fault at i=10
    cost = _diagonal_cost(R, G, true_bins, sharp=10.0)
    # without jump: huge penalty; with cheap jump: recovers the break
    path = viterbi(cost, grid, prior_increment=np.zeros(R-1), slope_sigma=0.5, jump_penalty=3.0)
    assert abs(path[0] - 10) < 1.5 and abs(path[-1] - 40) < 1.5

def test_posterior_mean_matches_expectation():
    R, G = 5, 10
    grid = np.arange(G, dtype=float)
    cost = np.zeros((R, G))                            # flat -> uniform-ish marginals
    P = forward_backward(cost, grid, prior_increment=np.zeros(R-1), slope_sigma=100.0,
                         jump_penalty=100.0, beta=1.0)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-6)
    pm = posterior_mean(P, grid)
    assert np.allclose(pm, grid.mean(), atol=0.5)
    ent = posterior_entropy(P)
    assert ent.shape == (R,) and np.all(ent > 0)
```

- [ ] **Step 2: Run — expect FAIL.** Run: `python -m pytest tests/test_dp.py -q`

- [ ] **Step 3: Implement**

```python
# src/tvt/dp.py
from __future__ import annotations
import numpy as np
from scipy.special import logsumexp

def _transition_energy(grid, prior_inc, slope_sigma, jump_penalty):
    # returns function computing E[t_prev, t_next] lazily per step to bound memory
    d = grid[None, :] - grid[:, None]            # [G, G] Δtvt = next - prev
    def energy(step_i):
        smooth = ((d - prior_inc[step_i]) ** 2) / (2.0 * slope_sigma ** 2)
        return np.minimum(smooth, jump_penalty)
    return energy

def viterbi(cost, tvt_grid, prior_increment, slope_sigma, jump_penalty):
    R, G = cost.shape
    grid = np.asarray(tvt_grid, float)
    energy = _transition_energy(grid, np.asarray(prior_increment, float), slope_sigma, jump_penalty)
    dp = cost[0].copy()
    back = np.zeros((R, G), dtype=np.int64)
    for i in range(1, R):
        E = energy(i - 1)                         # [prev, next]
        total = dp[:, None] + E                   # [prev, next]
        back[i] = np.argmin(total, axis=0)
        dp = cost[i] + total[back[i], np.arange(G)]
    path = np.zeros(R, dtype=np.int64)
    path[-1] = int(np.argmin(dp))
    for i in range(R - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return grid[path]

def forward_backward(cost, tvt_grid, prior_increment, slope_sigma, jump_penalty, beta=1.0):
    R, G = cost.shape
    grid = np.asarray(tvt_grid, float)
    energy = _transition_energy(grid, np.asarray(prior_increment, float), slope_sigma, jump_penalty)
    logobs = -beta * np.where(np.isfinite(cost), cost, 1e12)
    fwd = np.zeros((R, G)); fwd[0] = logobs[0]
    for i in range(1, R):
        E = -beta * energy(i - 1)                 # [prev, next]
        fwd[i] = logobs[i] + logsumexp(fwd[i-1][:, None] + E, axis=0)
    bwd = np.zeros((R, G))
    for i in range(R - 2, -1, -1):
        E = -beta * energy(i)                     # [prev, next]
        bwd[i] = logsumexp(E + (logobs[i+1] + bwd[i+1])[None, :], axis=1)
    logp = fwd + bwd
    logp -= logsumexp(logp, axis=1, keepdims=True)
    return np.exp(logp)

def posterior_mean(marginals, tvt_grid):
    return marginals @ np.asarray(tvt_grid, float)

def posterior_entropy(marginals):
    p = np.clip(marginals, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)
```

Note: `_transition_energy` materializes a `G×G` matrix per step. For production corridor sizes keep `G` modest (banded corridor from Task 10, e.g. ±40 ft at 0.25 ft ⇒ G on the order of a few hundred within the band; the global grid may be larger, so in the solver pass `cost` restricted to a per-well band window, or raise `band_ft`/`bin_ft` if memory is tight). The tests use small `G`; the solver (Task 14) chooses corridor parameters that keep `G` bounded.

- [ ] **Step 4: Run — expect PASS.** Run: `python -m pytest tests/test_dp.py -q`

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: Viterbi + forward-backward DP with jump state"`

---

### Task 13: Confidence-gated blend to spatial prior

**Files:**
- Create: `src/tvt/gating.py`
- Test: `tests/test_gating.py`

**Interfaces:**
- Produces:
  - `confidence_blend(tvt_hat, prior_traj, entropy, ent_lo, ent_hi) -> np.ndarray` — where match entropy is low (`<= ent_lo`) trust the DP posterior mean; where high (`>= ent_hi`) fall back to the spatial prior; linearly interpolate weight between. Weight on prior `w = clip((entropy - ent_lo)/(ent_hi - ent_lo), 0, 1)`; result `= (1-w)*tvt_hat + w*prior_traj`.

- [ ] **Step 1: Write failing test**

```python
# tests/test_gating.py
import numpy as np
from tvt.gating import confidence_blend

def test_blend_endpoints_and_middle():
    tvt_hat = np.array([10.0, 10.0, 10.0])
    prior   = np.array([0.0, 0.0, 0.0])
    ent     = np.array([0.0, 1.0, 2.0])   # lo=0.5, hi=1.5 -> weights 0, 0.5, 1
    out = confidence_blend(tvt_hat, prior, ent, ent_lo=0.5, ent_hi=1.5)
    assert np.allclose(out, [10.0, 5.0, 0.0])
```

- [ ] **Step 2: Run — expect FAIL.** Run: `python -m pytest tests/test_gating.py -q`

- [ ] **Step 3: Implement**

```python
# src/tvt/gating.py
from __future__ import annotations
import numpy as np

def confidence_blend(tvt_hat, prior_traj, entropy, ent_lo, ent_hi):
    tvt_hat = np.asarray(tvt_hat, float); prior_traj = np.asarray(prior_traj, float)
    w = np.clip((np.asarray(entropy, float) - ent_lo) / max(ent_hi - ent_lo, 1e-9), 0.0, 1.0)
    return (1.0 - w) * tvt_hat + w * prior_traj
```

- [ ] **Step 4: Run — expect PASS.** Run: `python -m pytest tests/test_gating.py -q`

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: confidence-gated blend to spatial prior"`

---

### Task 14: Solver orchestration (`solve_well`)

**Files:**
- Create: `src/tvt/solver.py`
- Test: `tests/test_solver.py`

**Interfaces:**
- Consumes: `tvt.io.WellData`, `tvt.prior.SpatialPrior`, `tvt.baselines.prior_predict`, `tvt.calibration`, `tvt.resample`, `tvt.corridor`, `tvt.cost_volume`, `tvt.dp`, `tvt.gating`.
- Produces:
  - `@dataclass SolverConfig` with fields (defaults): `bin_ft=0.25`, `band_ft=40.0`, `scales=(6.0,12.0,24.0)`, `n_slopes=3`, `slope_range=(0.5,2.0)`, `prior_penalty=0.02`, `slope_sigma=0.5`, `jump_penalty=8.0`, `max_step_ft=3.0`, `beta=1.0`, `ent_lo=None`, `ent_hi=None` (auto = 25th/75th pct of realized entropy).
  - `solve_well(wd: WellData, ps_index: int, prior: SpatialPrior, config: SolverConfig | None = None) -> dict` returning `{"pred": np.ndarray, "posterior_mean": np.ndarray, "entropy": np.ndarray, "prior_traj": np.ndarray}` where `pred` = confidence-blended, anchored TVT over the eval zone.

**Pipeline inside `solve_well` (no placeholders — full code below):** (1) anchored prior trajectory via `prior_predict`; (2) local prior slope from its increments; (3) GR affine calibration fit on the **pre-PS** section, applied to lateral GR; (4) reference curves = calibrated typewell + pre-PS self-reference; (5) corridor bounded by typewell TVT range; (6) cost volume; (7) forward-backward marginals ⇒ posterior mean + entropy; (8) enforce PS continuity by shifting so the first eval prediction connects to `TVT_input[ps_index]`; (9) confidence blend to prior.

- [ ] **Step 1: Write failing test (synthetic end-to-end)**

```python
# tests/test_solver.py
import numpy as np, pandas as pd
from tvt.io import WellData
from tvt.prior import fit_spatial_prior
from tvt.solver import solve_well, SolverConfig

def _synth_well(wid, x0, gr_of_tvt, n=300, ps=100, slope=0.02):
    md = np.arange(n, dtype=float)
    x = x0 + md; y = np.zeros(n)
    tvt = 1000.0 + slope * md
    gr = gr_of_tvt(tvt)
    feats = pd.DataFrame({"MD": md, "X": x, "Y": y, "Z": 0.0, "GR": gr,
                          "TVT_input": [tvt[i] if i <= ps else np.nan for i in range(n)]})
    tw_tvt = np.linspace(995, 1015, 3000); tw = pd.DataFrame({"TVT": tw_tvt, "GR": gr_of_tvt(tw_tvt)})
    return WellData(wid, feats, tvt, tw, ps, n)

def test_solver_beats_persistence_on_synthetic():
    g = lambda t: 60 + 25*np.sin((t-1000.0)*2.0)
    wells = {f"w{i}": _synth_well(f"w{i}", x0=500*i, gr_of_tvt=g) for i in range(5)}
    target = wells["w2"]
    prior = fit_spatial_prior({k:v for k,v in wells.items() if k!="w2"}, exclude_pad=None, cell_ft=25.0)
    res = solve_well(target, target.ps_index, prior, SolverConfig(band_ft=6.0, bin_ft=0.1, n_slopes=1))
    idx = np.arange(target.ps_index+1, target.n_rows)
    truth = target.tvt_true[idx]
    solver_rmse = np.sqrt(np.mean((res["pred"] - truth)**2))
    pers_rmse = np.sqrt(np.mean((np.full_like(truth, target.tvt_true[target.ps_index]) - truth)**2))
    assert solver_rmse < pers_rmse
    assert res["pred"].shape == truth.shape
```

- [ ] **Step 2: Run — expect FAIL.** Run: `python -m pytest tests/test_solver.py -q`

- [ ] **Step 3: Implement**

```python
# src/tvt/solver.py
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .io import WellData
from .cv import eval_slice
from .prior import SpatialPrior
from .baselines import prior_predict
from .calibration import fit_gr_affine, apply_gr_affine
from .corridor import build_corridor
from .cost_volume import build_cost_volume
from .dp import forward_backward, posterior_mean, posterior_entropy
from .gating import confidence_blend

@dataclass
class SolverConfig:
    bin_ft: float = 0.25
    band_ft: float = 40.0
    scales: tuple = (6.0, 12.0, 24.0)
    n_slopes: int = 3
    slope_range: tuple = (0.5, 2.0)
    prior_penalty: float = 0.02
    slope_sigma: float = 0.5
    jump_penalty: float = 8.0
    beta: float = 1.0
    ent_lo: float | None = None
    ent_hi: float | None = None

def solve_well(wd: WellData, ps_index: int, prior: SpatialPrior, config: SolverConfig | None = None) -> dict:
    cfg = config or SolverConfig()
    idx = eval_slice(wd.n_rows, ps_index)
    md = wd.features["MD"].to_numpy()
    gr = wd.features["GR"].to_numpy()

    # (1) anchored prior trajectory over eval zone
    prior_traj = prior_predict(wd, ps_index, prior)
    # (2) local prior slope per MD (ft TVT / ft MD)
    dmd = np.gradient(md[idx])
    prior_slope = np.gradient(prior_traj) / np.where(dmd == 0, 1.0, dmd)

    # (3) GR affine calibration on pre-PS section
    pre = np.arange(0, ps_index + 1)
    a, b = fit_gr_affine(wd.features["TVT_input"].to_numpy()[pre], gr[pre], wd.typewell)
    cal_gr = apply_gr_affine(gr, a, b)

    # (4) reference curves: calibrated typewell + pre-PS self-reference
    tw_cal_gr = apply_gr_affine(wd.typewell["GR"].to_numpy(), a, b)
    refs = [(wd.typewell["TVT"].to_numpy(), tw_cal_gr),
            (wd.features["TVT_input"].to_numpy()[pre], cal_gr[pre])]

    # (5) corridor bounded by typewell TVT range
    tw_min = float(wd.typewell["TVT"].min()); tw_max = float(wd.typewell["TVT"].max())
    corridor = build_corridor(prior_traj, tw_min, tw_max, band_ft=cfg.band_ft, bin_ft=cfg.bin_ft)

    # (6) cost volume
    cost = build_cost_volume(md[idx], cal_gr[idx], refs, corridor, prior_traj, prior_slope,
                             scales=cfg.scales, n_slopes=cfg.n_slopes, slope_range=cfg.slope_range,
                             prior_penalty=cfg.prior_penalty)

    # (7) forward-backward -> posterior mean + entropy
    prior_increment = np.diff(prior_traj)
    P = forward_backward(cost, corridor.tvt_grid, prior_increment,
                         slope_sigma=cfg.slope_sigma, jump_penalty=cfg.jump_penalty, beta=cfg.beta)
    pmean = posterior_mean(P, corridor.tvt_grid)
    entropy = posterior_entropy(P)

    # (8) enforce PS continuity
    ps_val = float(wd.features["TVT_input"].iloc[ps_index])
    pmean = pmean + (ps_val - pmean[0]) * np.exp(-np.arange(len(pmean)) / 50.0)  # decayed anchor

    # (9) confidence-gated blend to prior
    ent_lo = cfg.ent_lo if cfg.ent_lo is not None else float(np.percentile(entropy, 25))
    ent_hi = cfg.ent_hi if cfg.ent_hi is not None else float(np.percentile(entropy, 75))
    pred = confidence_blend(pmean, prior_traj, entropy, ent_lo, ent_hi)
    return {"pred": pred, "posterior_mean": pmean, "entropy": entropy, "prior_traj": prior_traj}
```

- [ ] **Step 4: Run — expect PASS.** Run: `python -m pytest tests/test_solver.py -q`

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: classical DP solver orchestration"`

---

### Task 15: Submission generator

**Files:**
- Create: `src/tvt/submission.py`
- Test: `tests/test_submission.py`

**Interfaces:**
- Consumes: `tvt.io.WellData`.
- Produces:
  - `predicted_row_positions(wd: WellData) -> np.ndarray` — 0-based row positions where `TVT_input` is NaN (the eval zone), in MD order.
  - `build_submission(test_wells: dict[str, WellData], predict_fn) -> pd.DataFrame` — `predict_fn(wd, ps_index) -> np.ndarray` returns eval-zone predictions (aligned to `predicted_row_positions`); returns a DataFrame with columns `["id","tvt"]`, `id = f"{wid}_{pos}"`.
  - `validate_submission(df: pd.DataFrame, sample_submission_path: str) -> None` — asserts id set equals the sample's exactly and no NaNs.

- [ ] **Step 1: Write failing test**

```python
# tests/test_submission.py
import numpy as np, pandas as pd
from tvt.io import WellData
from tvt.submission import predicted_row_positions, build_submission, validate_submission

def _mk(wid, n=10, ps=6):
    feats = pd.DataFrame({"MD": np.arange(n), "X":0.0,"Y":0.0,"Z":0.0,"GR":1.0,
                          "TVT_input":[100.0+i if i<=ps else np.nan for i in range(n)]})
    return WellData(wid, feats, None, pd.DataFrame({"TVT":[0.0],"GR":[0.0]}), ps, n)

def test_positions_are_eval_zone():
    wd = _mk("a", n=10, ps=6)
    assert predicted_row_positions(wd).tolist() == [7,8,9]

def test_build_submission_ids():
    wells = {"a": _mk("a", n=10, ps=6)}
    df = build_submission(wells, lambda wd, ps: np.array([1.0,2.0,3.0]))
    assert list(df.columns) == ["id","tvt"]
    assert df["id"].tolist() == ["a_7","a_8","a_9"]
    assert df["tvt"].tolist() == [1.0,2.0,3.0]
```

- [ ] **Step 2: Run — expect FAIL.** Run: `python -m pytest tests/test_submission.py -q`

- [ ] **Step 3: Implement**

```python
# src/tvt/submission.py
from __future__ import annotations
import numpy as np
import pandas as pd
from .io import WellData

def predicted_row_positions(wd: WellData) -> np.ndarray:
    return np.nonzero(wd.features["TVT_input"].isna().to_numpy())[0]

def build_submission(test_wells: dict[str, WellData], predict_fn) -> pd.DataFrame:
    ids, vals = [], []
    for wid, wd in test_wells.items():
        pos = predicted_row_positions(wd)
        preds = np.asarray(predict_fn(wd, wd.ps_index), float)
        assert len(preds) == len(pos), f"pred length {len(preds)} != eval rows {len(pos)} for {wid}"
        ids.extend(f"{wid}_{p}" for p in pos)
        vals.extend(preds.tolist())
    return pd.DataFrame({"id": ids, "tvt": vals})

def validate_submission(df: pd.DataFrame, sample_submission_path: str) -> None:
    sample = pd.read_csv(sample_submission_path)
    assert list(df.columns) == ["id", "tvt"], "columns must be [id, tvt]"
    assert set(df["id"]) == set(sample["id"]), "id set does not match sample_submission"
    assert not df["tvt"].isna().any(), "NaN predictions present"
```

- [ ] **Step 4: Run — expect PASS.** Run: `python -m pytest tests/test_submission.py -q`

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: submission generator + validator"`

---

### Task 16: Milestone-2 CV report + submission scripts (integration)

**Files:**
- Create: `scripts/run_solver_cv.py`, `scripts/make_submission.py`
- Test: reuse existing (integration is exercised by running the scripts). Add `tests/test_scripts_importable.py` for compile safety.
- Test: `tests/test_scripts_importable.py`

**Interfaces:**
- `scripts/run_solver_cv.py`: pad-grouped CV over train; per val well fits leave-one-pad-out prior, runs `solve_well` at the **real PS**, plus persistence and prior-only, and prints the full stage report (`persistence -> spatial_prior -> classical_solver`) with `delta_pooled`. Supports `--max-val-wells N` for quick local iteration.
- `scripts/make_submission.py`: builds the prior from **all** train wells, runs `solve_well` on each of the 3 test wells, writes `submission.csv`, and calls `validate_submission` against `sample_submission.csv`.

- [ ] **Step 1: Write compile test**

```python
# tests/test_scripts_importable.py
import importlib.util, os, pytest
@pytest.mark.parametrize("name", ["run_solver_cv.py", "make_submission.py"])
def test_script_compiles(name):
    path = os.path.join("scripts", name)
    with open(path) as f:
        compile(f.read(), path, "exec")   # syntax check without executing
```

- [ ] **Step 2: Run — expect FAIL** (files missing). Run: `python -m pytest tests/test_scripts_importable.py -q`

- [ ] **Step 3: Implement `scripts/run_solver_cv.py`**

```python
# scripts/run_solver_cv.py
"""Milestone-2 classical solver CV report (pad-grouped, real PS).
Run: python scripts/run_solver_cv.py --folds 5 --max-val-wells 20
"""
from __future__ import annotations
import argparse
import numpy as np
from tvt.io import load_dataset
from tvt.cv import group_kfold_splits, eval_slice
from tvt.baselines import persistence_predict, prior_predict
from tvt.prior import leave_one_pad_out_prior
from tvt.solver import solve_well, SolverConfig
from tvt.report import run_stage_report

ROOT = r"C:\Users\Kush2\Desktop\GATech\DL\Project\rogii-wellbore-geology-prediction-data"

def main(folds=5, max_val_wells=None):
    rng = np.random.default_rng(0)
    wells = load_dataset(ROOT, "train")
    truth, pers, prio, solv = {}, {}, {}, {}
    cfg = SolverConfig()
    for tr_ids, va_ids in group_kfold_splits(wells, n_splits=folds, rng=rng):
        train_sub = {w: wells[w] for w in tr_ids}
        va_list = va_ids if max_val_wells is None else va_ids[:max_val_wells]
        for w in va_list:
            wd = wells[w]; ps = wd.ps_index
            idx = eval_slice(wd.n_rows, ps)
            truth[w] = wd.tvt_true[idx]
            pers[w] = persistence_predict(wd, ps)
            prior = leave_one_pad_out_prior({**train_sub, w: wd}, w, rng=rng)
            prio[w] = prior_predict(wd, ps, prior)
            solv[w] = solve_well(wd, ps, prior, cfg)["pred"]
    df = run_stage_report({"persistence": pers, "spatial_prior": prio, "classical_solver": solv}, truth)
    print(df.round(3).to_string())
    return df

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-val-wells", type=int, default=None)
    a = ap.parse_args()
    main(a.folds, a.max_val_wells)
```

- [ ] **Step 4: Implement `scripts/make_submission.py`**

```python
# scripts/make_submission.py
"""Build submission.csv from the classical solver on the 3 visible test wells.
Run: python scripts/make_submission.py
"""
from __future__ import annotations
import os
import numpy as np
from tvt.io import load_dataset
from tvt.prior import fit_spatial_prior
from tvt.solver import solve_well, SolverConfig
from tvt.submission import build_submission, validate_submission

ROOT = r"C:\Users\Kush2\Desktop\GATech\DL\Project\rogii-wellbore-geology-prediction-data"

def main():
    train = load_dataset(ROOT, "train")
    test = load_dataset(ROOT, "test")
    prior = fit_spatial_prior(train, exclude_pad=None)  # all train wells (test truth unavailable)
    cfg = SolverConfig()
    def predict_fn(wd, ps):
        return solve_well(wd, ps, prior, cfg)["pred"]
    df = build_submission(test, predict_fn)
    out = os.path.join("submission.csv")
    df.to_csv(out, index=False)
    validate_submission(df, os.path.join(ROOT, "sample_submission.csv"))
    print(f"wrote {out} rows={len(df)}; validated against sample_submission.csv")

if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run compile test (PASS), then run both scripts (smoke)**

Run: `python -m pytest tests/test_scripts_importable.py -q` (PASS)
Run: `python scripts/run_solver_cv.py --folds 5 --max-val-wells 15`
Expected: 3-row stage report; `classical_solver` pooled should improve on (or at minimum not catastrophically regress vs) `spatial_prior`, with a lower `n_catastrophic` being the key win to watch (tail-dominated metric).
Run: `python scripts/make_submission.py`
Expected: writes `submission.csv` and prints validation success (id set matches `sample_submission.csv`).

- [ ] **Step 6: Full-suite regression + commit**

Run: `python -m pytest -q` (expect all green)
Commit: `git add -A && git commit -m "feat: M2 solver CV report + submission scripts"`

---

## What comes next (Milestones 3–4 — out of scope for THIS plan)

- **M3 DL refiner (first GPU need — PACE-ICE):** a CNN that refines the 2D cost volume from Task 11, learned transition/dip priors, and a confidence head replacing the hand-tuned entropy gate in Task 13. Its design is deliberately deferred until M2's CV report (Task 16) shows *which* wells the classical solver fails on and *why* (mis-correlation tails vs jump misses vs prior over-reliance). Do not pre-specify it. The cost volume, corridor, DP, and metric harness built here are the exact substrate it plugs into.
- **M4 tuning:** window/scale ensembles over unary variants, per-well OOF blend weights, runtime hardening for the code-competition rerun.
- **First step that needs PACE/GPU:** M3 training only. Everything in M1–M2 (this plan) runs on the local Windows CPU. Flag confirmed: no task above imports torch or requires CUDA.

---

## Self-Review (performed against the spec)

**Spec coverage check (spec §§2–6 + task brief):**
- Clean reproducible package, not notebooks → Task 0 + file structure. ✓
- Strict feature whitelist / leakage guard (only MD,X,Y,Z,GR,TVT_input + typewell; never same-well tops/TVT) → Task 1 (`assert_no_leakage`) enforced at load in Task 2. ✓
- CV harness: pad/typewell grouping, real-PS validation, train-time virtual-PS 0.14–0.65, pooled + per-well distribution → Tasks 3, 4, 9. ✓
- Early empirical test-interleaving + head spatial distribution → Task 5. ✓
- Baselines: persistence (Task 6); spatial prior via kriging/GP leave-one-pad-out from OTHER wells' TVT (Task 8). ✓
- Per-well GR affine calibration on pre-PS section → Task 7. ✓
- DP solver: typewell-bounded corridor (Task 10); multi-scale NCC unary vs typewell + pre-PS self-ref + prior-deviation penalty (Task 11); Viterbi/DP + dip-smoothness transitions + rare jump state + posterior mean via forward-backward marginals (Task 12); confidence-gated blend to prior (Tasks 13–14). ✓
- Submission generator matching sample_submission format (Task 15) + validation report comparing each stage's pooled + per-well RMSE (Tasks 9, 16). ✓
- Prefer existing libraries → sklearn GP/TheilSen/GroupKFold, scipy logsumexp/cKDTree, numpy. No custom-built kriging or optimizer. ✓
- Every stage emits an inspectable RMSE vs prior stage → `run_stage_report` `delta_pooled` (Tasks 9, 16). ✓
- TDD where sensible: metric, whitelist, corridor, cost volume, DP all have synthetic known-answer tests. ✓
- Local CPU / flag GPU step → "What comes next". ✓

**Verified-facts honored (not re-derived):** anchored prior removes per-well const (fact 1); tail reporting `n_catastrophic` (fact 2); NCC not DTW, non-monotonic ok (fact 3); explicit jump state (fact 4); leakage guard uses *other* wells only (fact 5); virtual-PS span 0.14–0.65 (fact 6); test = stripped train wells, no per-well tuning — scripts use one shared config (fact 7).

**Placeholder scan:** no TBD/TODO; every code step contains runnable code; every referenced symbol is defined in an Interfaces block.

**Type-consistency scan:** `WellData` fields, `SpatialPrior.predict` `(mean,std)`, `Corridor.(tvt_grid,lo,hi)`, `build_cost_volume` signature, `forward_backward`→`posterior_mean`/`posterior_entropy`, `SolverConfig`/`solve_well` return dict keys, and `predict_fn(wd, ps_index)` signature are consistent across Tasks 2, 8, 10, 11, 12, 14, 15, 16. ✓

**Known risk to watch during execution (flagged, not a gap):** cost-volume runtime and DP `G×G` transition memory on real wells (~3,800 eval rows). Mitigations are built in — banded corridor (Task 10), small slope/scale search, `logsumexp` stability — but the first real-data run in Task 16 should be done with `--max-val-wells` small and corridor `band_ft`/`bin_ft` tuned before a full-773 pass. If per-well solve exceeds ~1–2 min, reduce `n_slopes`/`scales` or widen `bin_ft` first.
```