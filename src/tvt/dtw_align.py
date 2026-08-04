"""Subsequence-DTW GR-alignment TVT predictor (tops-free).

Aligns the lateral GR(MD) trace to the typewell GR(TVT) profile by elastic
warping and reads off predicted TVT per eval-zone row. Uses ONLY the whitelist
features (MD, X, Y, Z, GR, TVT_input) plus the well's own typewell -- no
formation tops, no offset-well surface.

Two matchers:

* ``dtw_global`` -- one banded subsequence DTW of the *whole* eval-zone lateral
  GR against the typewell GR. Asymmetric step {(1,0),(1,1),...,(1,max_adv)}:
  each MD step advances the typewell TVT index by 0..max_adv bins. This is the
  canonical "the lateral is a stretched traversal of a portion of the typewell"
  alignment. TVT is monotonic non-decreasing along MD (bounded dip). Anchored at
  the PS TVT and confined to a +/-band_ft corridor around a per-well baseline.

* ``dtw_window`` -- sliding-window local DTW. For each (strided) eval anchor an
  MD window of lateral GR is elastically matched (banded DTW) against the
  typewell over a corridor of candidate TVT centres; the best-cost centre is the
  anchor TVT. Non-monotonic (each anchor independent), so it captures up/down
  undulation the global monotonic warp cannot. Anchors are interpolated to every
  eval row and PS-anchored.

Both return ``(pred_tvt, confidence)`` over the eval slice; confidence is a
normalised alignment quality in [0, 1] (higher = better match).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .io import WellData
from .cv import eval_slice
from .calibration import fit_gr_affine, apply_gr_affine
from .resample import sample_curve


# --------------------------------------------------------------------------- #
# GR preprocessing
# --------------------------------------------------------------------------- #
def _despike(y, k=9, nsig=4.0):
    """Rolling-median despike; NaNs preserved. k = odd window (samples)."""
    y = np.asarray(y, float)
    n = y.size
    if n == 0:
        return y
    h = k // 2
    out = y.copy()
    # pad with edge; compute median ignoring NaN in each window
    pad = np.concatenate([np.full(h, y[0]), y, np.full(h, y[-1])])
    med = np.empty(n)
    for i in range(n):
        w = pad[i:i + k]
        med[i] = np.nanmedian(w) if np.any(np.isfinite(w)) else np.nan
    resid = y - med
    mad = np.nanmedian(np.abs(resid))
    if mad and np.isfinite(mad):
        bad = np.abs(resid) > nsig * 1.4826 * mad
        out[bad] = med[bad]
    return out


def _prep_curves(wd: WellData, ps_index: int, despike_k: int):
    """Return calibrated, despiked lateral GR (all rows), typewell (tvt, gr) and
    a robust GR scale. Affine fit on the pre-PS section (known TVT<->GR)."""
    gr = wd.features["GR"].to_numpy(float)
    tvt_in = wd.features["TVT_input"].to_numpy(float)
    pre = np.arange(0, ps_index + 1)
    a, b = fit_gr_affine(tvt_in[pre], gr[pre], wd.typewell)
    cal_lat = apply_gr_affine(_despike(gr, despike_k), a, b)
    tw_tvt = wd.typewell["TVT"].to_numpy(float)
    tw_gr = _despike(wd.typewell["GR"].to_numpy(float), despike_k)
    gr_scale = float(np.nanstd(tw_gr)) or 1.0
    return cal_lat, tw_tvt, tw_gr, gr_scale, (a, b)


def _baseline(wd: WellData, ps_index: int, idx, mode: str):
    """Per-well baseline TVT trajectory over eval rows (tops-free)."""
    ps_tvt = float(wd.features["TVT_input"].iloc[ps_index])
    if mode == "persistence":
        return np.full(idx.size, ps_tvt)
    if mode == "dip":
        # local dip from the last stretch of known TVT_input vs MD, extrapolated
        md = wd.features["MD"].to_numpy(float)
        tvt_in = wd.features["TVT_input"].to_numpy(float)
        lo = max(0, ps_index - 300)
        m = np.isfinite(tvt_in[lo:ps_index + 1])
        xx = md[lo:ps_index + 1][m]
        yy = tvt_in[lo:ps_index + 1][m]
        if xx.size >= 10:
            s = np.polyfit(xx, yy, 1)[0]
            s = float(np.clip(s, -0.05, 0.05))  # cap extrapolated dip
        else:
            s = 0.0
        return ps_tvt + s * (md[idx] - md[ps_index])
    raise ValueError(mode)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class DTWConfig:
    band_ft: float = 80.0          # corridor half-width around baseline
    bin_ft: float = 0.5            # TVT grid spacing
    max_adv: int = 3               # ref TVT bins advanced per MD step (dip cap)
    prior_penalty: float = 0.02    # pull toward baseline (per (dev/band)^2)
    start_penalty: float = 0.5     # soft PS-anchor penalty on the start bin
    despike_k: int = 9
    baseline: str = "persistence"
    # windowed matcher
    win_ft: float = 150.0          # MD half-window for local DTW
    stride_ft: float = 8.0         # anchor spacing (eval rows)
    cand_step_ft: float = 1.0      # candidate TVT centre spacing
    sakoe_band: int = 8            # DTW band (samples) for windowed matcher
    win_qstep_ft: float = 3.0      # query subsample step inside window (ft)


# --------------------------------------------------------------------------- #
# Global banded subsequence DTW (monotonic, elastic)
# --------------------------------------------------------------------------- #
def dtw_global(wd: WellData, ps_index: int, cfg: DTWConfig | None = None):
    cfg = cfg or DTWConfig()
    idx = eval_slice(wd.n_rows, ps_index)
    if idx.size == 0:
        return np.array([]), np.array([])
    cal_lat, tw_tvt, tw_gr, gr_scale, _ = _prep_curves(wd, ps_index, cfg.despike_k)
    q = cal_lat[idx]                       # lateral GR over eval rows
    base = _baseline(wd, ps_index, idx, cfg.baseline)
    ps_tvt = float(wd.features["TVT_input"].iloc[ps_index])

    # corridor TVT grid, clipped to the typewell TVT support
    tw_min, tw_max = float(np.nanmin(tw_tvt)), float(np.nanmax(tw_tvt))
    g_lo = max(tw_min, float(base.min()) - cfg.band_ft)
    g_hi = min(tw_max, float(base.max()) + cfg.band_ft)
    g_lo = min(g_lo, ps_tvt); g_hi = max(g_hi, ps_tvt)
    grid = np.arange(g_lo, g_hi + 0.5 * cfg.bin_ft, cfg.bin_ft)
    G = grid.size
    ref = sample_curve(tw_tvt, tw_gr, grid)          # typewell GR on grid

    # per-row corridor bounds (into grid)
    lo = np.clip(np.searchsorted(grid, base - cfg.band_ft, "left"), 0, G - 1)
    hi = np.clip(np.searchsorted(grid, base + cfg.band_ft, "right") - 1, 0, G - 1)

    N = idx.size
    BIG = 1e12
    # emission cost [N, G]: (Δlevel/scale)^2 + prior pull; +inf outside corridor
    dev = (grid[None, :] - base[:, None]) / cfg.band_ft
    emit = ((q[:, None] - ref[None, :]) / gr_scale) ** 2 + cfg.prior_penalty * dev ** 2
    nan_rows = ~np.isfinite(q)
    if nan_rows.any():
        emit[nan_rows] = cfg.prior_penalty * dev[nan_rows] ** 2   # no GR evidence
    band_mask = (np.arange(G)[None, :] < lo[:, None]) | (np.arange(G)[None, :] > hi[:, None])
    emit = np.where(band_mask, BIG, emit)

    # soft PS start: dp_prev over grid = start_penalty*((grid-ps_tvt)/band)^2
    j0 = int(np.clip(round((ps_tvt - g_lo) / cfg.bin_ft), 0, G - 1))
    dp_prev = cfg.start_penalty * ((grid - ps_tvt) / cfg.band_ft) ** 2
    dp_prev = np.where((np.arange(G) < lo[0]) | (np.arange(G) > hi[0]), BIG, dp_prev)

    adv = np.zeros((N, G), dtype=np.int8)
    for i in range(N):
        # best_prev[j] = min_{a=0..max_adv} dp_prev[j-a]
        best = dp_prev.copy()
        best_a = np.zeros(G, dtype=np.int8)
        for a in range(1, cfg.max_adv + 1):
            shifted = np.empty(G); shifted[:] = BIG
            shifted[a:] = dp_prev[:-a]
            better = shifted < best
            best = np.where(better, shifted, best)
            best_a = np.where(better, np.int8(a), best_a)
        adv[i] = best_a
        dp_prev = emit[i] + best

    # backtrack: subsequence -> end at argmin of last row
    path = np.empty(N, dtype=np.int64)
    j = int(np.argmin(dp_prev))
    end_cost = float(dp_prev[j])
    for i in range(N - 1, -1, -1):
        path[i] = j
        j = j - int(adv[i, j])
        j = max(j, 0)
    pred = grid[path]
    # confidence: mean per-row level residual -> squashed to [0,1]
    res = np.abs(q - ref[path]) / gr_scale
    conf = np.exp(-np.nanmean(res)) if np.isfinite(np.nanmean(res)) else 0.0
    conf = float(np.full(N, conf)[0]) if N else 0.0
    return pred, np.full(N, conf)


# --------------------------------------------------------------------------- #
# Sliding-window local DTW (non-monotonic, elastic)
# --------------------------------------------------------------------------- #
def _banded_dtw_cost(q, R, band):
    """Vectorised banded DTW distance from one query window ``q`` (len W) to
    every candidate reference window in ``R`` (shape [C, M]).

    Sakoe-Chiba band ``band``; step set {(1,1),(1,0),(0,1)} (symmetric). Returns
    length-C array of path costs normalised by W. Local cost = squared diff.
    """
    W = q.shape[0]
    C, M = R.shape
    INF = 1e18
    # dp over reference index for each query step, vectorised across C
    prev = np.full((C, M), INF)
    # first query row
    d0 = (q[0] - R) ** 2                       # [C, M]
    prev[:, 0] = d0[:, 0]
    for m in range(1, M):
        prev[:, m] = d0[:, m] + prev[:, m - 1]
    for t in range(1, W):
        d = (q[t] - R) ** 2                    # [C, M]
        cur = np.full((C, M), INF)
        lo = max(0, t - band); hi = min(M, t + band + 1)
        # m within band; recurrence needs cur[:,m-1] so scan m ascending
        for m in range(lo, hi):
            best = prev[:, m]                  # (1,0): from (t-1,m)
            if m > 0:
                best = np.minimum(best, prev[:, m - 1])   # (1,1)
                best = np.minimum(best, cur[:, m - 1])    # (0,1)
            cur[:, m] = d[:, m] + best
        prev = cur
    return prev[:, M - 1] / W


def dtw_window(wd: WellData, ps_index: int, cfg: DTWConfig | None = None):
    cfg = cfg or DTWConfig()
    idx = eval_slice(wd.n_rows, ps_index)
    if idx.size == 0:
        return np.array([]), np.array([])
    cal_lat, tw_tvt, tw_gr, gr_scale, _ = _prep_curves(wd, ps_index, cfg.despike_k)
    md = wd.features["MD"].to_numpy(float)
    base = _baseline(wd, ps_index, idx, cfg.baseline)
    ps_tvt = float(wd.features["TVT_input"].iloc[ps_index])
    tw_min, tw_max = float(np.nanmin(tw_tvt)), float(np.nanmax(tw_tvt))

    md_eval = md[idx]
    N = idx.size
    # anchor rows (strided) in eval-row space
    md_step = float(np.nanmedian(np.diff(md_eval))) or 1.0
    stride = max(1, int(round(cfg.stride_ft / md_step)))
    anchors = np.arange(0, N, stride)
    if anchors[-1] != N - 1:
        anchors = np.append(anchors, N - 1)

    # query subsample offsets inside the MD window
    qstep = max(1, int(round(cfg.win_qstep_ft / md_step)))
    off = np.arange(-int(cfg.win_ft), int(cfg.win_ft) + 1, cfg.win_qstep_ft)
    # candidate TVT centres relative to baseline
    rel = np.arange(-cfg.band_ft, cfg.band_ft + 0.5 * cfg.cand_step_ft, cfg.cand_step_ft)

    a_tvt = np.empty(anchors.size)
    a_conf = np.empty(anchors.size)
    for k, ai in enumerate(anchors):
        m0 = md_eval[ai]
        q = sample_curve(md, cal_lat, m0 + off)      # lateral GR window (level)
        valid = np.isfinite(q)
        if valid.sum() < 0.4 * q.size:
            a_tvt[k] = base[ai]; a_conf[k] = 0.0
            continue
        qz = q.copy(); qz[~valid] = np.nanmean(q)
        centres = base[ai] + rel
        ok = (centres >= tw_min) & (centres <= tw_max)
        centres_ok = centres[ok]
        if centres_ok.size == 0:
            a_tvt[k] = base[ai]; a_conf[k] = 0.0
            continue
        # reference windows: typewell GR over TVT = centre + off (unit nominal
        # slope in the window frame; DTW absorbs the true slope within the band)
        tvt_q = centres_ok[:, None] + off[None, :]       # [C, M]
        R = sample_curve(tw_tvt, tw_gr, tvt_q.ravel()).reshape(tvt_q.shape)
        cost = _banded_dtw_cost(qz / gr_scale, R / gr_scale, cfg.sakoe_band)
        # soft baseline pull on candidate centres
        cost = cost + cfg.prior_penalty * (rel[ok] / cfg.band_ft) ** 2
        j = int(np.argmin(cost))
        a_tvt[k] = centres_ok[j]
        a_conf[k] = float(np.exp(-cost[j]))

    # PS-anchor the first anchor toward continuity, then interpolate to all rows
    a_tvt[0] = a_tvt[0] * 0.5 + ps_tvt * 0.5
    pred = np.interp(np.arange(N), anchors, a_tvt)
    conf = np.interp(np.arange(N), anchors, a_conf)
    # enforce exact PS continuity with a short decayed anchor
    decay = np.exp(-np.arange(N) / 40.0)
    pred = pred + (ps_tvt - pred[0]) * decay
    return pred, conf
