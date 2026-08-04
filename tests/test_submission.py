"""Tests for the submission id/format + TVT reconstruction logic.

Pure logic (no torch, no PACE env, no trained model): a synthetic well with NaN
``TVT_input`` rows must yield exactly the right ids, and the reconstructed TVT
must equal ``base + residual`` over those rows. Also covers the validator's
id-set / NaN / range checks.
"""
import numpy as np
import pandas as pd
import pytest

from tvt.submission import (eval_row_indices, reconstruct_tvt, submission_ids,
                            build_submission_frame, validate_submission)


def _synthetic_tvt_input(n=20, ps=7):
    """TVT_input known on rows 0..ps, NaN on ps+1..n-1 (the eval zone)."""
    ti = np.arange(n, dtype=float)
    ti[ps + 1:] = np.nan
    return ti, ps


def test_eval_row_indices_are_nan_rows():
    ti, ps = _synthetic_tvt_input(n=20, ps=7)
    rows = eval_row_indices(ti)
    np.testing.assert_array_equal(rows, np.arange(ps + 1, 20))


def test_eval_row_indices_handles_interior_gap():
    """NaN rows are picked up regardless of position (not just a contiguous tail)."""
    ti = np.array([0.0, 1.0, np.nan, 3.0, np.nan, np.nan], dtype=float)
    np.testing.assert_array_equal(eval_row_indices(ti), np.array([2, 4, 5]))


def test_submission_ids_format():
    assert submission_ids("00e12e8b", [2083, 2084]) == ["00e12e8b_2083", "00e12e8b_2084"]


def test_reconstruct_tvt_is_base_plus_resid():
    base = np.full(10, 5000.0)
    resid = np.linspace(0, 9, 10)
    tvt = reconstruct_tvt(base, resid)
    np.testing.assert_allclose(tvt, 5000.0 + resid)


def test_reconstruct_shape_mismatch_raises():
    with pytest.raises(ValueError):
        reconstruct_tvt(np.zeros(5), np.zeros(4))


def test_build_frame_ids_and_values_line_up():
    ti, ps = _synthetic_tvt_input(n=12, ps=4)
    rows = eval_row_indices(ti)                       # rows 5..11
    base = np.full(12, 100.0)
    resid = np.arange(12, dtype=float)                # residual per row
    tvt = reconstruct_tvt(base, resid)
    df = build_submission_frame({"wA": (rows, tvt[rows])})
    assert list(df["id"]) == [f"wA_{r}" for r in rows]
    # each emitted value is base + residual at that row
    np.testing.assert_allclose(df["tvt"].to_numpy(), 100.0 + rows.astype(float))


def test_validate_passes_on_matching_id_set():
    rows_a = eval_row_indices(_synthetic_tvt_input(n=8, ps=3)[0])   # 4..7
    rows_b = eval_row_indices(_synthetic_tvt_input(n=6, ps=1)[0])   # 2..5
    per_well = {
        "wA": (rows_a, np.full(rows_a.size, 50.0)),
        "wB": (rows_b, np.full(rows_b.size, 60.0)),
    }
    df = build_submission_frame(per_well)
    sample = pd.DataFrame({"id": list(df["id"]), "tvt": 0.0})
    tw_ranges = {"wA": (40.0, 60.0), "wB": (55.0, 65.0)}
    summary = validate_submission(df, sample, tw_ranges=tw_ranges)
    assert summary["id_set_match"] is True
    assert summary["n_rows"] == len(df)
    assert summary["per_well"]["wA"]["n"] == rows_a.size


def test_validate_fails_on_missing_id():
    rows = eval_row_indices(_synthetic_tvt_input(n=8, ps=3)[0])
    df = build_submission_frame({"wA": (rows, np.full(rows.size, 50.0))})
    sample = pd.DataFrame({"id": list(df["id"]) + ["wA_99"], "tvt": 0.0})  # one extra
    with pytest.raises(AssertionError, match="id set mismatch"):
        validate_submission(df, sample)


def test_validate_fails_on_nan_value():
    rows = eval_row_indices(_synthetic_tvt_input(n=8, ps=3)[0])
    vals = np.full(rows.size, 50.0); vals[0] = np.nan
    df = build_submission_frame({"wA": (rows, vals)})
    sample = pd.DataFrame({"id": list(df["id"]), "tvt": 0.0})
    with pytest.raises(AssertionError, match="non-finite"):
        validate_submission(df, sample)


def test_validate_fails_on_out_of_range():
    rows = eval_row_indices(_synthetic_tvt_input(n=8, ps=3)[0])
    df = build_submission_frame({"wA": (rows, np.full(rows.size, 500.0))})  # far above range
    sample = pd.DataFrame({"id": list(df["id"]), "tvt": 0.0})
    with pytest.raises(AssertionError, match="range violations"):
        validate_submission(df, sample, tw_ranges={"wA": (40.0, 60.0)})
