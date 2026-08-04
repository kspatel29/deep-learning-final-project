"""Per-well feature builder for the residual-from-anchored-baseline DL model.

The model predicts a DRIFT CORRECTION (residual) on top of an anchored, flat
persistence baseline, conditioned on a GR value-match cost curve. This module
turns one ``WellData`` + a (possibly virtual) PS index into the per-MD feature
matrix, the flat baseline, and the target residual (``TVT - base``).

Leakage discipline (mirrors ``tvt.whitelist``):
  * Features are derived ONLY from MD, X, Y, Z, GR, TVT_input (the whitelist)
    plus typewell-derived and OTHER-well-derived (marker-surface) quantities.
  * The same well's formation tops (MARKER_COLUMNS) and its true ``TVT`` NEVER
    enter the feature matrix. ``TVT`` appears only as the (held-out) target.
  * ``build_features`` asserts the emitted column names contain no leakage
    column, so a regression in the feature list fails loudly.
"""
from __future__ import annotations
from dataclasses import dataclass
import os
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .io import WellData
from .cv import eval_slice
from .calibration import fit_gr_affine, apply_gr_affine
from .resample import sample_curve
from .prior import SpatialPrior
from .whitelist import assert_no_leakage

# Scalar (non-cost-curve) feature column names, in emission order.
SCALAR_FEATURES = [
    "cal_gr",          # per-well affine-calibrated lateral GR (level match)
    "gr_missing",      # 1.0 where lateral GR is NaN
    "dX", "dY", "dZ",  # per-MD-step trajectory deltas
    "incl_proxy",      # dZ / ds  (vertical fraction of the step = inclination proxy)
    "md_step",         # MD spacing (ft)
    "marker_drift",    # marker_prior_TVT(MD) - base(MD)  (geology's dip suggestion)
    "heel_resid",      # known residual on the heel/context; 0 on the eval zone
    "is_context",      # 1.0 on the heel/context rows, 0.0 on the eval zone
]


@dataclass
class WellFeatures:
    well_id: str
    F: np.ndarray                 # [n_rows, D] float32 feature matrix
    base: np.ndarray              # [n_rows] flat persistence baseline (= TVT_input[ps])
    target_residual: np.ndarray | None  # [n_rows] TVT - base, or None for test wells
    eval_mask: np.ndarray         # [n_rows] bool, True on the eval zone (rows > ps)
    context_mask: np.ndarray      # [n_rows] bool, True on the heel/context
    ps_index: int
    md: np.ndarray                # [n_rows]
    feature_names: list[str]
    # Typewell tokens for the cross-attention variant (None for the CNN path).
    # [T, 2] float32: column 0 = TVT RELATIVE to base_const (ft), column 1 =
    # per-well-standardized typewell GR (same GR units as the calibrated lateral
    # GR, so the two logs are comparable). Precomputed ONCE per (well, ps) variant
    # -- fixed given the well + PS, so no per-epoch rebuild. Leakage-safe: derived
    # only from this well's typewell + the pre-PS GR affine (no tops / true TVT).
    tw_tokens: np.ndarray | None = None

    @property
    def n_rows(self) -> int:
        return self.F.shape[0]

    @property
    def dim(self) -> int:
        return self.F.shape[1]

    @property
    def n_tokens(self) -> int:
        return 0 if self.tw_tokens is None else int(self.tw_tokens.shape[0])


def value_cost_offsets(half_width_ft: float = 40.0, step_ft: float = 1.0) -> np.ndarray:
    """Symmetric offset grid (ft) for the GR value-match window around ``base``."""
    n = int(round(half_width_ft / step_ft))
    return np.arange(-n, n + 1, dtype=float) * step_ft


def gr_value_cost_curve(cal_gr: np.ndarray, base_const: float, refs, gr_scale: float,
                        offsets: np.ndarray, cap: float = 25.0) -> np.ndarray:
    """GR value-match cost curve, ``[n_rows, K]`` (K = len(offsets)).

    For each MD row ``i`` and each candidate TVT offset ``base_const + offset[k]``
    the cost is ``min_ref ((cal_gr[i] - ref_GR(candidate)) / gr_scale)**2`` -- i.e.
    how badly the calibrated lateral GR *level* matches the reference GR(TVT) at
    that candidate stratigraphic offset. This is the raw correlation signal the
    network learns to trust (low cost => that offset explains the GR).

    Because ``base`` is FLAT (persistence), the candidate TVT axis is identical
    for every row, so the reference GR is sampled once and broadcast -- the whole
    curve is a single vectorized op. Semantics match ``tvt.cost_volume``'s value
    term: candidates outside a reference's TVT support get the cap (no edge-hold
    extrapolation match), and a NaN lateral-GR row carries no evidence -> zeros.
    """
    offsets = np.asarray(offsets, float)
    cand_tvt = base_const + offsets                      # [K]
    K = cand_tvt.size
    per_ref = np.full((len(refs), K), cap, float)
    for j, (ref_tvt, ref_gr) in enumerate(refs):
        ref_tvt = np.asarray(ref_tvt, float)
        ref_gr = np.asarray(ref_gr, float)
        m = ~(np.isnan(ref_tvt) | np.isnan(ref_gr))
        if m.sum() < 2:
            continue
        s_lo, s_hi = float(np.nanmin(ref_tvt[m])), float(np.nanmax(ref_tvt[m]))
        ref_val = sample_curve(ref_tvt, ref_gr, cand_tvt)   # [K]
        oos = (cand_tvt < s_lo) | (cand_tvt > s_hi)
        per_ref[j] = np.where(oos, np.nan, ref_val)         # store sampled GR; cost below
    # cost[i,k] = min over refs of ((cal_gr[i] - ref_val_k)/scale)^2
    cal = np.asarray(cal_gr, float)[:, None]                 # [R,1]
    ref_gr_k = per_ref[None, :, :]                           # [1, n_ref, K]
    diff = (cal[:, None, :] - ref_gr_k) / gr_scale           # [R, n_ref, K]
    cost = diff ** 2
    cost = np.where(np.isnan(cost), cap, cost)               # oos / missing ref -> cap
    curve = np.minimum(cost.min(axis=1), cap)                # [R, K]
    # NaN lateral GR carries no stratigraphic evidence -> zero (flat) curve.
    nan_gr = np.isnan(np.asarray(cal_gr, float))
    curve[nan_gr, :] = 0.0
    return curve.astype(np.float32)


def _smooth_along(values: np.ndarray, coord: np.ndarray, half_width_ft: float) -> np.ndarray:
    """NaN-aware Gaussian smoothing of ``values`` along an axis ``coord`` (ft).

    ``half_width_ft`` is the Gaussian sigma in feet; it is converted to a sample
    sigma via the median |spacing| of ``coord`` (samples are treated as evenly
    spaced -- an approximation adequate for a smoothing feature). Missing
    (non-finite) samples are excluded via normalized convolution: a row with no
    finite support within the kernel stays NaN (and is zeroed downstream by
    ``gr_value_cost_curve``). ``half_width_ft <= 0`` returns a copy unchanged.
    """
    v = np.asarray(values, float)
    if half_width_ft is None or half_width_ft <= 0:
        return v.copy()
    finite = np.isfinite(v)
    if finite.sum() < 2:
        return v.copy()
    coord = np.asarray(coord, float)
    d = np.abs(np.diff(coord))
    d = d[np.isfinite(d) & (d > 0)]
    step = float(np.median(d)) if d.size else 1.0
    if not np.isfinite(step) or step <= 0:
        step = 1.0
    sigma = float(half_width_ft) / step
    if sigma <= 0:
        return v.copy()
    vf = np.where(finite, v, 0.0)
    w = finite.astype(float)
    num = gaussian_filter1d(vf, sigma, mode="nearest")
    den = gaussian_filter1d(w, sigma, mode="nearest")
    return np.where(den > 1e-6, num / den, np.nan)


def multiscale_value_cost_curve(cal_gr: np.ndarray, missing: np.ndarray, base_const: float,
                                refs, gr_scale: float, offsets: np.ndarray, md: np.ndarray,
                                scales, cap: float = 25.0) -> np.ndarray:
    """Concatenate per-scale GR value-cost curves -> ``[n_rows, K * n_scales]``.

    For scale ``0`` the block is byte-identical to ``gr_value_cost_curve`` on the
    raw (0-filled) calibrated GR and references. For scale ``s > 0`` both the
    lateral calibrated GR (smoothed along MD, NaN-aware via ``missing``) and each
    reference GR(TVT) (smoothed along its TVT axis) are Gaussian-smoothed at
    sigma ``s`` ft BEFORE the value-cost is computed. Scales are concatenated in
    the given order; blocks stay finite (NaN-safe).
    """
    blocks = []
    # NaN-carrying lateral GR (missing rows -> NaN so smoothing skips them, and
    # unsupported rows are zeroed by gr_value_cost_curve). At scale 0 the raw
    # 0-filled cal_gr is used unchanged -> exact equivalence with the old path.
    cal_gr_nan = np.where(np.asarray(missing, bool), np.nan, cal_gr)
    for s in scales:
        if s is None or float(s) <= 0:
            blocks.append(gr_value_cost_curve(cal_gr, base_const, refs, gr_scale, offsets, cap))
        else:
            sm_cal = _smooth_along(cal_gr_nan, md, float(s))
            sm_refs = [(rt, _smooth_along(rg, rt, float(s))) for rt, rg in refs]
            blocks.append(gr_value_cost_curve(sm_cal, base_const, sm_refs, gr_scale, offsets, cap))
    return np.concatenate(blocks, axis=1).astype(np.float32)


def marker_prior_trajectory(wd: WellData, ps_index: int, surface: SpatialPrior) -> np.ndarray:
    """Full-length marker-prior TVT trajectory ``top(X,Y) - Z + c`` over ALL rows.

    Generalizes ``baselines.marker_prior_predict`` (which returns the eval slice
    only) to the whole sequence, with the per-well constant ``c`` calibrated so
    the trajectory equals the known TVT at the PS point. ``surface`` must be an
    out-of-fold marker-elevation ``SpatialPrior`` (fit on OTHER pads).
    """
    x = wd.features["X"].to_numpy(float)
    y = wd.features["Y"].to_numpy(float)
    z = wd.features["Z"].to_numpy(float)
    top, _ = surface.predict(x, y)
    c = float(wd.features["TVT_input"].iloc[ps_index]) - (float(top[ps_index]) - float(z[ps_index]))
    return top - z + c


def build_typewell_tokens(tw_tvt: np.ndarray, tw_gr_cal: np.ndarray, base_const: float,
                          crop_ft: float | None = None) -> np.ndarray:
    """Build the [T, 2] typewell token matrix for the cross-attention model.

    column 0 = ``tw_tvt - base_const`` (TVT relative to the well's flat base, ft);
    column 1 = per-well-standardized typewell GR. ``tw_gr_cal`` must already be in
    the same GR units as the calibrated lateral GR (i.e. the RAW typewell GR, which
    is the calibration target -- lateral GR is mapped onto it). Optionally crops to
    tokens within ``+/- crop_ft`` of the base (a generous memory bound, WIDER than
    the attention window so the in-model window mask still excludes tokens). Always
    returns at least one token (the nearest to base) so attention never sees T==0.
    """
    tvt = np.asarray(tw_tvt, float)
    gr = np.asarray(tw_gr_cal, float)
    m = np.isfinite(tvt) & np.isfinite(gr)
    tvt, gr = tvt[m], gr[m]
    if tvt.size == 0:
        # No usable typewell -> a single zero token (masked/near-base; attention
        # context collapses to ~persistence, which is the safe fallback).
        return np.zeros((1, 2), dtype=np.float32)
    rel = tvt - float(base_const)
    if crop_ft is not None and crop_ft > 0:
        keep = np.abs(rel) <= float(crop_ft)
        if not keep.any():
            keep = np.zeros(rel.size, bool)
            keep[int(np.argmin(np.abs(rel)))] = True  # nearest token -> never T==0
        rel, gr = rel[keep], gr[keep]
    gr_mean = float(np.mean(gr))
    gr_std = float(np.std(gr)) or 1.0
    gr_z = (gr - gr_mean) / gr_std
    tokens = np.column_stack([rel, gr_z]).astype(np.float32)
    return np.nan_to_num(tokens, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_features(wd: WellData, ps_index: int, surface: SpatialPrior | None = None,
                   *, half_width_ft: float = 40.0, offset_step_ft: float = 1.0,
                   gr_scale: float | None = None, use_heel_residual: bool = True,
                   gr_scales=(0.0,), value_curve: np.ndarray | None = None,
                   build_tw_tokens: bool = False, attn_crop_ft: float | None = 300.0) -> WellFeatures:
    """Build the per-MD feature matrix for one well at ``ps_index``.

    ``base`` (persistence) is FLAT at ``TVT_input[ps_index]`` over the whole
    sequence; the target residual is ``TVT - base`` (0 on flat wells, growing on
    dipping wells). Pass a precomputed ``value_curve`` to skip recomputation.

    ``gr_scales`` is the list of Gaussian smoothing half-widths (ft) for the
    value-cost curve; ``(0.0,)`` (the default) reproduces the single-scale
    pointwise cost exactly. For n scales the value-cost block has width
    ``len(offsets) * n`` (scales concatenated in order).
    """
    n = wd.n_rows
    md = wd.features["MD"].to_numpy(float)
    x = wd.features["X"].to_numpy(float)
    y = wd.features["Y"].to_numpy(float)
    z = wd.features["Z"].to_numpy(float)
    gr = wd.features["GR"].to_numpy(float)
    tvt_in = wd.features["TVT_input"].to_numpy(float)

    ps_index = int(ps_index)
    base_const = float(tvt_in[ps_index])
    base = np.full(n, base_const, dtype=float)

    # ---- GR affine calibration on the pre-PS section (known TVT<->GR) ----
    pre = np.arange(0, ps_index + 1)
    a, b = fit_gr_affine(tvt_in[pre], gr[pre], wd.typewell)
    gr_missing = np.isnan(gr).astype(float)
    # A NaN GR reading carries no evidence: zero the calibrated-GR level and let
    # the gr_missing flag mark it. Leaving NaN here would poison the whole matrix
    # (the zero-init head multiplies features by 0, and 0*NaN = NaN).
    cal_gr = np.where(np.isnan(gr), 0.0, apply_gr_affine(gr, a, b))

    # reference GR(TVT) curves: calibrated typewell + pre-PS self-reference
    tw_tvt = wd.typewell["TVT"].to_numpy(float)
    tw_cal_gr = apply_gr_affine(wd.typewell["GR"].to_numpy(float), a, b)
    refs = [(tw_tvt, tw_cal_gr), (tvt_in[pre], cal_gr[pre])]
    if gr_scale is None:
        all_gr = np.concatenate([np.asarray(g, float) for _, g in refs])
        gr_scale = float(np.nanstd(all_gr)) or 1.0

    # ---- trajectory deltas ----
    def _delta(v):
        d = np.empty_like(v)
        d[0] = 0.0
        d[1:] = np.diff(v)
        return d
    dX, dY, dZ = _delta(x), _delta(y), _delta(z)
    md_step = _delta(md)
    ds = np.sqrt(dX ** 2 + dY ** 2 + dZ ** 2)
    safe_ds = np.where(ds > 1e-9, ds, 1.0)
    incl = np.where(ds > 1e-9, dZ / safe_ds, 0.0)   # vertical fraction of the step

    # ---- marker-prior drift feature (geology's dip suggestion vs base) ----
    if surface is not None:
        marker_traj = marker_prior_trajectory(wd, ps_index, surface)
        marker_drift = marker_traj - base
    else:
        marker_drift = np.zeros(n)

    # ---- context / eval masks ----
    eval_idx = eval_slice(n, ps_index)
    eval_mask = np.zeros(n, dtype=bool)
    eval_mask[eval_idx] = True
    context_mask = ~eval_mask
    is_context = context_mask.astype(float)

    # ---- target residual (only if truth available) ----
    if wd.tvt_true is not None:
        target_residual = np.asarray(wd.tvt_true, float) - base
    else:
        target_residual = None

    # ---- known heel residual as input (0 on eval; leakage-safe: uses TVT_input) ----
    heel_resid = np.zeros(n)
    if use_heel_residual:
        heel_resid[context_mask] = (tvt_in[context_mask] - base[context_mask])
        heel_resid = np.where(np.isnan(heel_resid), 0.0, heel_resid)

    # ---- value-match cost curve (the key conditioning) ----
    offsets = value_cost_offsets(half_width_ft, offset_step_ft)
    scales = [float(s) for s in (gr_scales if gr_scales is not None else (0.0,))]
    if not scales:
        scales = [0.0]
    if value_curve is None:
        value_curve = multiscale_value_cost_curve(
            cal_gr, np.isnan(gr), base_const, refs, gr_scale, offsets, md, scales)
    K = value_curve.shape[1]

    scalar = np.column_stack([
        cal_gr, gr_missing, dX, dY, dZ, incl, md_step,
        marker_drift, heel_resid, is_context,
    ]).astype(np.float32)
    F = np.concatenate([scalar, value_curve], axis=1).astype(np.float32)
    # Safety net: the model must never see NaN/inf (a single one poisons the
    # zero-init head via 0*NaN=NaN). Informative missingness is already carried
    # by the gr_missing flag and the value-curve zeroing.
    F = np.nan_to_num(F, nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32)
    feature_names = list(SCALAR_FEATURES) + [f"vcost_{i}" for i in range(K)]

    assert_no_leakage(feature_names)  # hard guard: no TVT / marker columns leaked
    assert F.shape[0] == n and F.shape[1] == len(feature_names)

    # Typewell tokens for the cross-attention variant (opt-in; CNN path skips).
    # Uses the RAW typewell GR (the calibration target) so its units match the
    # calibrated lateral GR; TVT is relative to the same base_const as the tokens'
    # position axis. Leakage-safe: only this well's typewell + pre-PS affine.
    tw_tokens = None
    if build_tw_tokens:
        tw_tvt = wd.typewell["TVT"].to_numpy(float)
        tw_gr_raw = wd.typewell["GR"].to_numpy(float)
        tw_tokens = build_typewell_tokens(tw_tvt, tw_gr_raw, base_const, crop_ft=attn_crop_ft)

    return WellFeatures(
        well_id=wd.well_id, F=F, base=base, target_residual=target_residual,
        eval_mask=eval_mask, context_mask=context_mask, ps_index=ps_index,
        md=md, feature_names=feature_names, tw_tokens=tw_tokens,
    )


# --------------------------------------------------------------------------- #
# Caching for the value-cost curves (the expensive-to-recompute conditioning). #
# --------------------------------------------------------------------------- #
def _cache_path(cache_dir: str, well_id: str, ps_index: int,
                half_width_ft: float, offset_step_ft: float) -> str:
    tag = f"{well_id}_ps{ps_index}_hw{half_width_ft:g}_st{offset_step_ft:g}.npy"
    return os.path.join(cache_dir, tag)


def cached_value_curve(wd: WellData, ps_index: int, cache_dir: str | None = None,
                       *, half_width_ft: float = 40.0, offset_step_ft: float = 1.0,
                       gr_scale: float | None = None) -> np.ndarray:
    """Return the GR value-cost curve, loading from / saving to ``cache_dir``.

    The curve depends only on well-intrinsic quantities (calibrated GR, typewell,
    base = TVT_input[ps]) -- NOT on the CV fold or the marker surface -- so it is
    safe to precompute once per (well, ps) and reuse across folds/epochs. Used for
    the fixed-real-PS path (validation, or non-augmented training). Virtual-PS
    training recomputes on the fly (cheap: one vectorized op).
    """
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        path = _cache_path(cache_dir, wd.well_id, int(ps_index), half_width_ft, offset_step_ft)
        if os.path.exists(path):
            return np.load(path)
    # recompute
    gr = wd.features["GR"].to_numpy(float)
    tvt_in = wd.features["TVT_input"].to_numpy(float)
    pre = np.arange(0, int(ps_index) + 1)
    a, b = fit_gr_affine(tvt_in[pre], gr[pre], wd.typewell)
    cal_gr = apply_gr_affine(gr, a, b)
    tw_cal_gr = apply_gr_affine(wd.typewell["GR"].to_numpy(float), a, b)
    refs = [(wd.typewell["TVT"].to_numpy(float), tw_cal_gr), (tvt_in[pre], cal_gr[pre])]
    if gr_scale is None:
        all_gr = np.concatenate([np.asarray(g, float) for _, g in refs])
        gr_scale = float(np.nanstd(all_gr)) or 1.0
    offsets = value_cost_offsets(half_width_ft, offset_step_ft)
    curve = gr_value_cost_curve(cal_gr, float(tvt_in[int(ps_index)]), refs, gr_scale, offsets)
    if cache_dir is not None:
        np.save(path, curve)
    return curve


# --------------------------------------------------------------------------- #
# Dataset-level feature normalization (standardization).                       #
# --------------------------------------------------------------------------- #
@dataclass
class Normalizer:
    mean: np.ndarray   # [D]
    std: np.ndarray    # [D]

    def apply(self, F: np.ndarray) -> np.ndarray:
        return ((F - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict:
        return {"mean": self.mean, "std": self.std}

    @staticmethod
    def from_dict(d: dict) -> "Normalizer":
        return Normalizer(np.asarray(d["mean"], np.float32), np.asarray(d["std"], np.float32))


def compute_normalizer(feature_list: list[WellFeatures], eps: float = 1e-6) -> Normalizer:
    """Per-column mean/std over the stacked feature rows of the given wells."""
    F = np.concatenate([wf.F for wf in feature_list], axis=0).astype(np.float64)
    mean = F.mean(axis=0)
    std = F.std(axis=0)
    std = np.where(std < eps, 1.0, std)
    return Normalizer(mean.astype(np.float32), std.astype(np.float32))


# --------------------------------------------------------------------------- #
# Whole-WellFeatures disk persistence (optional one-time precompute cache).     #
# Distinct from ``cached_value_curve`` (which caches only the vcost curve):     #
# this stores the FULL feature bundle keyed by (well_id, ps) so a re-run of     #
# training skips build_features entirely. Raw (un-normalized) F is stored so    #
# the normalizer is recomputed fresh each run.                                  #
# --------------------------------------------------------------------------- #
def save_well_features(wf: WellFeatures, path: str) -> str:
    """Persist a WellFeatures bundle to ``path`` (``.npz`` appended if absent)."""
    if not path.endswith(".npz"):
        path = path + ".npz"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tr = wf.target_residual
    tw = wf.tw_tokens
    np.savez(
        path,
        F=wf.F, base=wf.base,
        target_residual=(np.zeros(0) if tr is None else np.asarray(tr)),
        has_target=np.array([tr is not None]),
        eval_mask=wf.eval_mask, context_mask=wf.context_mask,
        ps_index=np.array([wf.ps_index]), md=wf.md,
        feature_names=np.array(wf.feature_names),  # '<U..' dtype -> no pickle
        tw_tokens=(np.zeros((0, 2), np.float32) if tw is None else np.asarray(tw)),
        has_tw_tokens=np.array([tw is not None]),
    )
    return path


def load_well_features(path: str, well_id: str) -> WellFeatures:
    """Reload a WellFeatures bundle written by ``save_well_features``."""
    if not path.endswith(".npz"):
        path = path + ".npz"
    d = np.load(path, allow_pickle=False)
    has = bool(d["has_target"][0])
    # Backward compat: older npz files predate the token block.
    has_tw = bool(d["has_tw_tokens"][0]) if "has_tw_tokens" in d else False
    return WellFeatures(
        well_id=well_id, F=d["F"], base=d["base"],
        target_residual=(d["target_residual"] if has else None),
        eval_mask=d["eval_mask"], context_mask=d["context_mask"],
        ps_index=int(d["ps_index"][0]), md=d["md"],
        feature_names=[str(x) for x in d["feature_names"]],
        tw_tokens=(d["tw_tokens"] if has_tw else None),
    )
