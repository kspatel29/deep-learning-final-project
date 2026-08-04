from __future__ import annotations
import numpy as np
from scipy.special import logsumexp

# ---------------------------------------------------------------------------
# Transition model
#   smooth (dip) prior : Gaussian on (Δtvt - prior_increment), sigma=slope_sigma
#   rare jump state    : flat energy cap `jump_penalty` allowing any bin
#   E(p, n) = min( (Δ - inc)^2 / (2 sigma^2), jump_penalty ),  Δ = grid[n]-grid[p]
#
# Two evaluation paths:
#   * max_step_ft is None  -> exact full G×G matrix (used by the unit tests;
#     small G). E = min(smooth, jump).
#   * max_step_ft set       -> BANDED: the smooth Gaussian is restricted to
#     |Δ| <= max_step_ft (a window of few bins on the uniform grid); the jump
#     term is a global constant floor allowing any bin. This keeps a real-well
#     pass at O(R * G * W) instead of O(R * G^2). For forward-backward the
#     banded transition is a *mixture* (Gaussian + uniform floor), the standard
#     robust-HMM transition, which decomposes cleanly in log-space.
# ---------------------------------------------------------------------------


def _band_bins(grid, max_step_ft):
    bin_ft = float(grid[1] - grid[0]) if grid.size > 1 else 1.0
    return int(np.ceil(max_step_ft / bin_ft)) if max_step_ft is not None else None


def viterbi(cost, tvt_grid, prior_increment, slope_sigma, jump_penalty, max_step_ft=None):
    """MAP path as TVT values (length R)."""
    R, G = cost.shape
    grid = np.asarray(tvt_grid, float)
    inc = np.asarray(prior_increment, float)
    dp = cost[0].copy()
    back = np.zeros((R, G), dtype=np.int64)

    if max_step_ft is None:
        d = grid[None, :] - grid[:, None]  # [prev, next] Δ
        for i in range(1, R):
            E = np.minimum(((d - inc[i - 1]) ** 2) / (2.0 * slope_sigma ** 2), jump_penalty)
            total = dp[:, None] + E
            back[i] = np.argmin(total, axis=0)
            dp = cost[i] + total[back[i], np.arange(G)]
    else:
        bb = _band_bins(grid, max_step_ft)
        bin_ft = float(grid[1] - grid[0]) if G > 1 else 1.0
        idx = np.arange(G)
        for i in range(1, R):
            smooth_min = np.full(G, np.inf)
            smooth_arg = np.zeros(G, dtype=np.int64)
            for k in range(-bb, bb + 1):
                delta = k * bin_ft
                e = ((delta - inc[i - 1]) ** 2) / (2.0 * slope_sigma ** 2)
                # next bin n gets prev bin p = n - k
                prev = idx - k
                valid = (prev >= 0) & (prev < G)
                cand = np.full(G, np.inf)
                cand[valid] = dp[prev[valid]] + e
                improve = cand < smooth_min
                smooth_min = np.where(improve, cand, smooth_min)
                smooth_arg = np.where(improve, np.clip(prev, 0, G - 1), smooth_arg)
            jmin = int(np.argmin(dp))
            jump_val = dp[jmin] + jump_penalty
            use_jump = jump_val < smooth_min
            trans_min = np.where(use_jump, jump_val, smooth_min)
            back[i] = np.where(use_jump, jmin, smooth_arg)
            dp = cost[i] + trans_min

    path = np.zeros(R, dtype=np.int64)
    path[-1] = int(np.argmin(dp))
    for i in range(R - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return grid[path]


def forward_backward(cost, tvt_grid, prior_increment, slope_sigma, jump_penalty,
                     beta=1.0, max_step_ft=None):
    """Posterior marginals P[R, G] (rows sum to 1 over in-band bins)."""
    R, G = cost.shape
    grid = np.asarray(tvt_grid, float)
    inc = np.asarray(prior_increment, float)
    logobs = -beta * np.where(np.isfinite(cost), cost, 1e12)

    if max_step_ft is None:
        d = grid[None, :] - grid[:, None]

        def logtrans(step_i):
            E = np.minimum(((d - inc[step_i]) ** 2) / (2.0 * slope_sigma ** 2), jump_penalty)
            return -beta * E  # [prev, next]

        fwd = np.zeros((R, G))
        fwd[0] = logobs[0]
        for i in range(1, R):
            fwd[i] = logobs[i] + logsumexp(fwd[i - 1][:, None] + logtrans(i - 1), axis=0)
        bwd = np.zeros((R, G))
        for i in range(R - 2, -1, -1):
            bwd[i] = logsumexp(logtrans(i) + (logobs[i + 1] + bwd[i + 1])[None, :], axis=1)
    else:
        bb = _band_bins(grid, max_step_ft)
        bin_ft = float(grid[1] - grid[0]) if G > 1 else 1.0
        idx = np.arange(G)
        log_floor = -beta * jump_penalty

        def _band_step(src, step_i, forward):
            """log( Σ_p exp(src[p]) * (gauss(Δ) + floor) ) for each target bin.

            forward=True: target n, prev p = n - k. Backward: target p, next n = p + k.
            """
            inc_i = inc[step_i]
            contrib = []  # list of [G] log-arrays over k, plus jump term
            for k in range(-bb, bb + 1):
                delta = k * bin_ft
                e = ((delta - inc_i) ** 2) / (2.0 * slope_sigma ** 2)
                if forward:
                    other = idx - k          # p = n - k
                else:
                    other = idx + k          # n = p + k
                valid = (other >= 0) & (other < G)
                col = np.full(G, -np.inf)
                col[valid] = src[other[valid]] - beta * e
                contrib.append(col)
            smooth = logsumexp(np.stack(contrib, axis=0), axis=0)
            jump = log_floor + logsumexp(src)  # uniform floor over all source bins
            return np.logaddexp(smooth, jump)

        fwd = np.zeros((R, G))
        fwd[0] = logobs[0]
        for i in range(1, R):
            fwd[i] = logobs[i] + _band_step(fwd[i - 1], i - 1, forward=True)
        bwd = np.zeros((R, G))
        for i in range(R - 2, -1, -1):
            bwd[i] = _band_step(logobs[i + 1] + bwd[i + 1], i, forward=False)

    logp = fwd + bwd
    logp -= logsumexp(logp, axis=1, keepdims=True)
    return np.exp(logp)


def posterior_mean(marginals, tvt_grid):
    return marginals @ np.asarray(tvt_grid, float)


def posterior_entropy(marginals):
    p = np.clip(marginals, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)
