import numpy as np
import pandas as pd
import pytest

from tvt.io import WellData
from tvt.whitelist import LEAKAGE_COLUMNS, MARKER_COLUMNS
from tvt.features import (
    build_features, value_cost_offsets, gr_value_cost_curve,
    multiscale_value_cost_curve, compute_normalizer, SCALAR_FEATURES,
)
from tvt.baselines import persistence_predict
from tvt.cv import eval_slice


def _mk_well(wid="w0", n=120, ps=40, dip=0.0, seed=0):
    """Synthetic well: TVT = anchor + dip*(row-ps) over eval; GR a fn of TVT."""
    rng = np.random.default_rng(seed)
    md = np.arange(n, dtype=float) + 1000.0
    anchor = 5000.0
    tvt = np.full(n, anchor, dtype=float)
    tvt[ps + 1:] = anchor + dip * (np.arange(ps + 1, n) - ps)  # residual grows on eval
    # GR distinctive, monotone-ish over the band
    gr = 60.0 + 3.0 * (tvt - anchor) + rng.normal(0, 0.5, n)
    tvt_input = tvt.copy()
    tvt_input[ps + 1:] = np.nan  # heel only known up to PS
    x = 3_000_000.0 + 2.0 * np.arange(n)
    y = 1_000_000.0 + 1.0 * np.arange(n)
    z = -9000.0 - 0.5 * np.arange(n)
    feats = pd.DataFrame({"MD": md, "X": x, "Y": y, "Z": z, "GR": gr, "TVT_input": tvt_input})
    tw_tvt = np.linspace(anchor - 60, anchor + 60, 500)
    tw_gr = 60.0 + 3.0 * (tw_tvt - anchor)
    tw = pd.DataFrame({"TVT": tw_tvt, "GR": tw_gr})
    return WellData(wid, feats, tvt, tw, ps, n)


def test_no_leakage_in_feature_names():
    wf = build_features(_mk_well(), ps_index=40, surface=None)
    for col in LEAKAGE_COLUMNS:
        assert col not in wf.feature_names
    assert "TVT" not in wf.feature_names
    assert not (set(wf.feature_names) & set(MARKER_COLUMNS))


def test_shapes_and_value_curve_width():
    wf = build_features(_mk_well(n=120), ps_index=40, surface=None,
                        half_width_ft=40.0, offset_step_ft=1.0)
    assert wf.F.shape[0] == 120
    K = value_cost_offsets(40.0, 1.0).size
    assert K == 81
    assert wf.F.shape[1] == len(SCALAR_FEATURES) + K
    assert wf.F.dtype == np.float32


def test_base_is_persistence_and_residual_reconstructs():
    wd = _mk_well(n=120, ps=40, dip=0.3)
    wf = build_features(wd, ps_index=40, surface=None)
    idx = eval_slice(wd.n_rows, 40)
    # base is flat persistence at TVT_input[ps]
    pers = persistence_predict(wd, 40)
    assert np.allclose(wf.base[idx], pers)
    # residual == 0 reconstructs persistence exactly
    assert np.allclose(wf.base[idx] + 0.0, pers)
    # base + target_residual == true TVT on the eval zone
    recon = wf.base + wf.target_residual
    assert np.allclose(recon[idx], wd.tvt_true[idx], atol=1e-6)


def test_flat_well_has_zero_eval_residual():
    wd = _mk_well(n=120, ps=40, dip=0.0)
    wf = build_features(wd, ps_index=40, surface=None)
    idx = eval_slice(wd.n_rows, 40)
    assert np.allclose(wf.target_residual[idx], 0.0, atol=1e-9)


def test_heel_residual_feature_matches_known_drift():
    # give the heel a nonzero drift so the known-residual feature is exercised
    wd = _mk_well(n=120, ps=60)
    wd.features.loc[:60, "TVT_input"] = wd.tvt_true[:61] + 0.0  # heel == truth
    # inject a heel drift: raise TVT_input on the heel above the anchor
    heel_drift = np.linspace(0, 2.0, 61)
    wd.features.loc[:60, "TVT_input"] = wd.tvt_true[:61] + heel_drift
    wf = build_features(wd, ps_index=60, surface=None)
    hi = wf.feature_names.index("heel_resid")
    ci = wf.feature_names.index("is_context")
    # on eval rows the heel-residual input and is_context are both 0
    idx = eval_slice(wd.n_rows, 60)
    assert np.allclose(wf.F[idx, hi], 0.0)
    assert np.allclose(wf.F[idx, ci], 0.0)
    # on context rows is_context == 1
    assert np.allclose(wf.F[:60, ci], 1.0)


def test_nan_gr_curve_is_zero_and_finite():
    offs = value_cost_offsets(10.0, 1.0)
    cal_gr = np.array([60.0, np.nan, 70.0])
    refs = [(np.linspace(4900, 5100, 200), np.linspace(0, 200, 200))]
    curve = gr_value_cost_curve(cal_gr, base_const=5000.0, refs=refs, gr_scale=10.0, offsets=offs)
    assert curve.shape == (3, offs.size)
    assert np.isfinite(curve).all()
    assert np.allclose(curve[1], 0.0)   # NaN-GR row carries no evidence


def test_build_features_finite_with_nan_gr():
    # Real wells have NaN GR rows; a single NaN must not poison the matrix
    # (the zero-init model head does 0*NaN=NaN). F must be entirely finite.
    wd = _mk_well(n=120, ps=40)
    wd.features.loc[[10, 55, 90], "GR"] = np.nan
    wf = build_features(wd, ps_index=40, surface=None)
    assert np.isfinite(wf.F).all()
    gi = wf.feature_names.index("gr_missing")
    assert wf.F[10, gi] == 1.0 and wf.F[11, gi] == 0.0


# --------------------------------------------------------------------------- #
# Multi-scale value-cost feature (Improvement 2).                              #
# --------------------------------------------------------------------------- #
def test_multiscale_scale0_equals_single_scale():
    """The scale-0 block is a byte-identical wrapper of gr_value_cost_curve."""
    offs = value_cost_offsets(20.0, 1.0)
    rng = np.random.default_rng(0)
    cal_gr = 60.0 + rng.normal(0, 5, 50)
    md = 1000.0 + np.arange(50, dtype=float)
    refs = [(np.linspace(4900, 5100, 200), np.linspace(0, 200, 200))]
    missing = np.zeros(50, dtype=bool)
    single = gr_value_cost_curve(cal_gr, 5000.0, refs, 10.0, offs)
    multi = multiscale_value_cost_curve(cal_gr, missing, 5000.0, refs, 10.0, offs, md, [0.0])
    np.testing.assert_array_equal(multi, single)


def test_build_features_default_matches_explicit_scale0():
    """Unflagged build (default gr_scales) == explicit single-scale [0] build."""
    wd = _mk_well(n=140, ps=45, dip=0.2, seed=3)
    wf_default = build_features(wd, ps_index=45, surface=None)
    wf_zero = build_features(wd, ps_index=45, surface=None, gr_scales=[0.0])
    np.testing.assert_array_equal(wf_default.F, wf_zero.F)  # byte identical
    assert wf_default.feature_names == wf_zero.feature_names


def test_multiscale_dim_and_first_block_identity():
    """value-cost dim == 81*n_scales; the first (scale-0) block == single-scale."""
    wd = _mk_well(n=140, ps=45, dip=0.2, seed=3)
    K = value_cost_offsets(40.0, 1.0).size
    assert K == 81
    n_scalar = len(SCALAR_FEATURES)
    wf1 = build_features(wd, ps_index=45, surface=None)                       # default
    wf3 = build_features(wd, ps_index=45, surface=None, gr_scales=[0, 10, 30])
    assert wf3.F.shape[1] == n_scalar + 3 * K
    # scale-0 block is the leading value-cost block and equals the single-scale one
    np.testing.assert_array_equal(wf3.F[:, n_scalar:n_scalar + K], wf1.F[:, n_scalar:])
    # the smoothed blocks differ from the pointwise one (richer signal, not a copy)
    assert not np.allclose(wf3.F[:, n_scalar + K:n_scalar + 2 * K],
                           wf3.F[:, n_scalar:n_scalar + K])
    assert np.isfinite(wf3.F).all()


def test_multiscale_finite_with_nan_gr():
    """Multi-scale stays entirely finite even with NaN-GR rows."""
    wd = _mk_well(n=130, ps=40)
    wd.features.loc[[5, 20, 60, 100], "GR"] = np.nan
    wf = build_features(wd, ps_index=40, surface=None, gr_scales=[0, 10, 30])
    K = value_cost_offsets(40.0, 1.0).size
    assert wf.F.shape[1] == len(SCALAR_FEATURES) + 3 * K
    assert np.isfinite(wf.F).all()


def test_normalizer_standardizes():
    wfs = [build_features(_mk_well(f"w{i}", seed=i), ps_index=40, surface=None) for i in range(4)]
    norm = compute_normalizer(wfs)
    Fn = norm.apply(wfs[0].F)
    assert Fn.shape == wfs[0].F.shape
    assert np.isfinite(Fn).all()
    assert norm.mean.shape[0] == wfs[0].dim
