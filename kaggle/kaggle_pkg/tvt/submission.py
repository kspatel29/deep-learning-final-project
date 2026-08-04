"""Pure helpers for building & validating the Kaggle submission.

The competition id set is defined by the EVAL zone: every 0-based row index of a
test well where ``TVT_input`` is NaN (the unknown lateral TVT we must predict).
The id is ``f"{well_id}_{row}"``. The predicted value is the reconstructed TVT
``base + residual`` at that row, where ``base`` is the flat persistence baseline
(``TVT_input`` at the last known / PS row) and ``residual`` is the model output.

These functions are deliberately pure (no I/O, no torch) so the id/format logic
is unit-testable without a trained model or the PACE environment.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def eval_row_indices(tvt_input) -> np.ndarray:
    """0-based row indices where ``TVT_input`` is NaN (the rows to predict).

    This is the canonical definition of the submission id set for one well and
    matches ``sample_submission.csv`` exactly (verified on the 3 visible test
    wells). It is robust to any interior gaps (does not assume a contiguous tail
    after the PS row).
    """
    ti = np.asarray(tvt_input, dtype=float)
    return np.nonzero(np.isnan(ti))[0]


def reconstruct_tvt(base: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """TVT = base + residual (full-length; caller slices to the eval rows)."""
    base = np.asarray(base, dtype=float)
    residual = np.asarray(residual, dtype=float)
    if base.shape != residual.shape:
        raise ValueError(f"base {base.shape} and residual {residual.shape} must match")
    return base + residual


def submission_ids(well_id: str, row_indices) -> list[str]:
    """``[f"{well_id}_{row}", ...]`` for each 0-based row index."""
    return [f"{well_id}_{int(r)}" for r in np.asarray(row_indices)]


def build_submission_frame(per_well: dict[str, tuple]) -> pd.DataFrame:
    """Assemble the ``id,tvt`` frame from ``{well_id: (row_indices, tvt_values)}``.

    ``tvt_values`` must be the reconstructed TVT already sliced to the same rows
    as ``row_indices``. Rows are emitted in well-then-row order.
    """
    ids: list[str] = []
    tvts: list[float] = []
    for wid, (rows, vals) in per_well.items():
        rows = np.asarray(rows)
        vals = np.asarray(vals, dtype=float)
        if rows.shape[0] != vals.shape[0]:
            raise ValueError(f"{wid}: {rows.shape[0]} rows vs {vals.shape[0]} values")
        ids.extend(f"{wid}_{int(r)}" for r in rows)
        tvts.extend(float(v) for v in vals)
    return pd.DataFrame({"id": ids, "tvt": tvts})


def validate_submission(df: pd.DataFrame, sample_df: pd.DataFrame,
                        tw_ranges: dict[str, tuple] | None = None,
                        range_pad_ft: float = 0.0) -> dict:
    """Validate a submission frame against ``sample_submission``.

    Checks (raises AssertionError on failure):
      * id set equals the sample id set exactly (same ids, same count, no dups);
      * ``tvt`` column has no NaN/inf;
      * (optional) each well's predicted TVT lies within its typewell TVT range
        (``tw_ranges[well_id] = (lo, hi)``), padded by ``range_pad_ft``.

    Returns a summary dict (n rows, per-well counts, global + per-well min/max).
    """
    ids = df["id"].to_numpy()
    assert len(ids) == len(set(ids)), "duplicate ids in submission"
    sub_ids = set(ids)
    samp_ids = set(sample_df["id"].to_numpy())
    missing = samp_ids - sub_ids
    extra = sub_ids - samp_ids
    assert not missing and not extra, (
        f"id set mismatch: {len(missing)} missing, {len(extra)} extra "
        f"(sample {len(samp_ids)} vs submission {len(sub_ids)})")

    tvt = df["tvt"].to_numpy(dtype=float)
    assert np.isfinite(tvt).all(), f"{int((~np.isfinite(tvt)).sum())} non-finite tvt values"

    well = df["id"].str.rsplit("_", n=1).str[0]
    per_well = {}
    range_violations = []
    for wid, sub in df.assign(_w=well).groupby("_w"):
        v = sub["tvt"].to_numpy(dtype=float)
        per_well[wid] = {"n": int(v.size), "min": float(v.min()), "max": float(v.max())}
        if tw_ranges is not None and wid in tw_ranges:
            lo, hi = tw_ranges[wid]
            lo -= range_pad_ft
            hi += range_pad_ft
            n_bad = int(((v < lo) | (v > hi)).sum())
            if n_bad:
                range_violations.append((wid, n_bad, lo, hi, float(v.min()), float(v.max())))
    assert not range_violations, f"TVT range violations: {range_violations}"

    return {
        "n_rows": int(len(df)),
        "n_wells": int(len(per_well)),
        "per_well": per_well,
        "tvt_min": float(tvt.min()),
        "tvt_max": float(tvt.max()),
        "id_set_match": True,
    }
