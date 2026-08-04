from __future__ import annotations
import numpy as np
from .resample import sample_curve


def ncc(a, b) -> float:
    """Normalized cross-correlation of two equal-length vectors.

    Mean-centred, unit-norm. Returns 0 for degenerate (zero-variance) input.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a - a.mean()
    b = b - b.mean()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def build_cost_volume(md, cal_lat_gr, ref_curves, corridor, prior_traj, prior_slope,
                      scales=(15.0, 30.0, 60.0), n_slopes=3, slope_range=(0.5, 2.0),
                      value_weight=1.0, ncc_weight=1.0, gr_scale=None,
                      prior_penalty=0.0, prior_std=None, band_sigma=None):
    """Unary cost ``cost[R, G]`` (R eval rows, G grid bins); out-of-band = +inf.

    For each eval row ``i`` and candidate grid bin ``t`` the unary combines:

    1. **Absolute GR-value match** (the primary localizer on near-horizontal
       wells): ``((cal_lat_gr[i] - ref_GR(t)) / gr_scale)**2``, taken as the
       *best* (min) over the reference curves. Because the wellbore barely moves
       in TVT over a long MD span, matching the calibrated GR *level* to the
       typewell GR(TVT) profile is what pins absolute stratigraphic position.
    2. **Slope-warped multi-scale NCC** (shape refinement where the wellbore
       crosses beds): an MD window of ``cal_lat_gr`` (lengths ``scales`` ft) is
       warped into TVT via a small local-slope search and matched (mean-centred
       NCC) against each reference curve; best NCC over scales/slopes/refs.
    3. **Marker-prior deviation penalty**, optionally down-weighted per row by
       the prior's GP std (``prior_std``): confident prior -> stronger pull.

    ``ref_curves`` is a list of ``(tvt_axis, gr_axis)`` reference logs (the
    calibrated typewell and the well's own pre-PS self-reference).
    """
    md = np.asarray(md, float)
    cal_lat_gr = np.asarray(cal_lat_gr, float)
    R = len(md)
    grid = corridor.tvt_grid
    G = grid.size

    if gr_scale is None:
        # scale from the reference GR spread (robust default)
        all_gr = np.concatenate([np.asarray(g, float) for _, g in ref_curves])
        gr_scale = float(np.nanstd(all_gr)) or 1.0
    # per-ref TVT support: a reference that does not cover a candidate TVT must
    # not win the value match via np.interp edge-hold extrapolation.
    ref_support = [(float(np.nanmin(t)), float(np.nanmax(t))) for t, _ in ref_curves]
    if band_sigma is None:
        band_sigma = max(1.0, 0.25 * (grid[-1] - grid[0]))

    # per-row prior confidence weight in [0, 1]: high GP std -> low weight
    if prior_std is not None and prior_penalty > 0.0:
        s = np.asarray(prior_std, float)
        s_ref = float(np.nanmedian(s)) or 1.0
        prior_conf = 1.0 / (1.0 + (s / s_ref) ** 2)
    else:
        prior_conf = np.ones(R)

    slope_factors = (np.array([1.0]) if n_slopes == 1
                     else np.linspace(slope_range[0], slope_range[1], n_slopes))
    scale_offsets = [np.linspace(-s, s, int(2 * s) + 1) for s in scales]

    cost = np.full((R, G), np.inf, dtype=float)

    for i in range(R):
        lo, hi = corridor.lo[i], corridor.hi[i]
        cand_bins = np.arange(lo, hi + 1)
        cand_tvt = grid[cand_bins]
        C = cand_bins.size

        # ---- (1) absolute GR-value match: min over refs of (Δgr / scale)^2 ----
        # A missing (NaN) lateral GR reading carries NO stratigraphic evidence:
        # it must leave the row FEASIBLE (zero value cost, so the prior/NCC and
        # DP continuity carry it) rather than poison the whole row to NaN. An
        # all-NaN/inf cost row makes forward_backward fall back to its -1e12
        # log-sentinel on every bin; with no finite in-band bin to anchor the
        # per-row logsumexp, thousands of such rows accumulate and overflow
        # double precision, corrupting the posterior (rows stop summing to 1 and
        # the posterior mean escapes the corridor by hundreds-thousands of ft).
        if value_weight != 0.0 and np.isfinite(cal_lat_gr[i]):
            value_cost = np.full(C, np.inf)
            for (ref_tvt, ref_gr), (s_lo, s_hi) in zip(ref_curves, ref_support):
                ref_val = sample_curve(ref_tvt, ref_gr, cand_tvt)
                vc = ((cal_lat_gr[i] - ref_val) / gr_scale) ** 2
                oos = (cand_tvt < s_lo) | (cand_tvt > s_hi)
                vc = np.where(oos, np.inf, vc)
                value_cost = np.minimum(value_cost, vc)
        else:
            value_cost = np.zeros(C)

        # ---- (2) slope-warped multi-scale NCC (best over scales/slopes/refs) --
        if ncc_weight != 0.0:
            best_ncc = np.full(C, -1.0)
            base_slope = prior_slope[i]
            for offs in scale_offsets:
                md_win = md[i] + offs
                lat_win = sample_curve(md, cal_lat_gr, md_win)
                lat_win = lat_win - lat_win.mean()
                ln = np.linalg.norm(lat_win)
                if ln < 1e-9:
                    continue
                lat_unit = lat_win / ln
                for sf in slope_factors:
                    slope = base_slope * sf
                    tvt_support = cand_tvt[:, None] + slope * offs[None, :]  # [C, W]
                    for ref_tvt, ref_gr in ref_curves:
                        ref_win = sample_curve(ref_tvt, ref_gr,
                                               tvt_support.ravel()).reshape(tvt_support.shape)
                        ref_win = ref_win - ref_win.mean(axis=1, keepdims=True)
                        rn = np.linalg.norm(ref_win, axis=1)
                        ok = rn > 1e-9
                        vals = np.zeros(C)
                        vals[ok] = (ref_win[ok] @ lat_unit) / rn[ok]
                        best_ncc = np.maximum(best_ncc, vals)
            ncc_cost = 1.0 - best_ncc
        else:
            ncc_cost = np.zeros(C)

        # ---- (3) marker-prior deviation penalty (GP-std gated) ----------------
        if prior_penalty > 0.0:
            prior_term = (prior_penalty * prior_conf[i]
                          * ((cand_tvt - prior_traj[i]) / band_sigma) ** 2)
        else:
            prior_term = 0.0

        cost[i, cand_bins] = (value_weight * value_cost
                              + ncc_weight * ncc_cost
                              + prior_term)
    return cost
