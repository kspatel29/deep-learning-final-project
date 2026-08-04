from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .io import WellData
from .cv import eval_slice
from .prior import SpatialPrior
from .baselines import marker_prior_predict
from .calibration import fit_gr_affine, apply_gr_affine
from .corridor import build_corridor
from .cost_volume import build_cost_volume
from .dp import forward_backward, posterior_mean, posterior_entropy
from .gating import confidence_blend


@dataclass
class SolverConfig:
    # corridor
    bin_ft: float = 0.5
    band_ft: float = 30.0
    # cost volume
    scales: tuple = (15.0, 30.0, 60.0)
    n_slopes: int = 3
    slope_range: tuple = (0.5, 2.0)
    value_weight: float = 1.0
    ncc_weight: float = 0.5
    prior_penalty: float = 0.05
    gr_scale: float | None = None
    # DP
    slope_sigma: float = 1.0
    jump_penalty: float = 4.0
    max_step_ft: float = 3.0
    beta: float = 1.0
    # gating (auto = 25th/75th pct of realized entropy when None)
    ent_lo: float | None = None
    ent_hi: float | None = None
    marker: str = "ANCC"
    ps_anchor_decay: float = 50.0


def solve_well(wd: WellData, ps_index: int, surface: SpatialPrior,
               config: SolverConfig | None = None) -> dict:
    """Classical GR-correlation DP solver for one well's eval zone.

    ``surface`` is a marker-elevation ``SpatialPrior`` (from
    ``prior.fit_marker_surface``); the prior trajectory is derived via
    ``baselines.marker_prior_predict`` (top(X,Y) - Z + PS-calibrated const).
    Returns ``{"pred", "posterior_mean", "entropy", "prior_traj"}`` where
    ``pred`` is the confidence-gated, PS-anchored TVT over the eval zone.
    """
    cfg = config or SolverConfig()
    idx = eval_slice(wd.n_rows, ps_index)
    md = wd.features["MD"].to_numpy()
    gr = wd.features["GR"].to_numpy()

    # (1) anchored marker-prior trajectory over the eval zone + GP-std confidence
    prior_traj = marker_prior_predict(wd, ps_index, surface)
    xq = wd.features["X"].to_numpy()[idx]
    yq = wd.features["Y"].to_numpy()[idx]
    _, prior_std = surface.predict(xq, yq, return_std=True)

    # (2) local prior slope (ft TVT per ft MD); MD step is ~1 ft on real wells
    dmd = np.gradient(md[idx])
    prior_slope = np.gradient(prior_traj) / np.where(dmd == 0, 1.0, dmd)

    # (3) GR affine calibration fit on the pre-PS section (known TVT<->GR)
    pre = np.arange(0, ps_index + 1)
    a, b = fit_gr_affine(wd.features["TVT_input"].to_numpy()[pre], gr[pre], wd.typewell)
    cal_gr = apply_gr_affine(gr, a, b)

    # (4) reference curves: calibrated typewell + pre-PS self-reference
    tw_cal_gr = apply_gr_affine(wd.typewell["GR"].to_numpy(), a, b)
    refs = [(wd.typewell["TVT"].to_numpy(), tw_cal_gr),
            (wd.features["TVT_input"].to_numpy()[pre], cal_gr[pre])]

    # (5) corridor bounded by the typewell TVT range
    tw_min = float(wd.typewell["TVT"].min())
    tw_max = float(wd.typewell["TVT"].max())
    corridor = build_corridor(prior_traj, tw_min, tw_max,
                              band_ft=cfg.band_ft, bin_ft=cfg.bin_ft)

    # (6) cost volume (value match + slope-warped NCC + std-gated prior penalty)
    cost = build_cost_volume(
        md[idx], cal_gr[idx], refs, corridor, prior_traj, prior_slope,
        scales=cfg.scales, n_slopes=cfg.n_slopes, slope_range=cfg.slope_range,
        value_weight=cfg.value_weight, ncc_weight=cfg.ncc_weight,
        gr_scale=cfg.gr_scale, prior_penalty=cfg.prior_penalty, prior_std=prior_std)

    # (7) forward-backward -> posterior mean + entropy (banded + jump state)
    prior_increment = np.diff(prior_traj)
    P = forward_backward(cost, corridor.tvt_grid, prior_increment,
                         slope_sigma=cfg.slope_sigma, jump_penalty=cfg.jump_penalty,
                         beta=cfg.beta, max_step_ft=cfg.max_step_ft)
    pmean = posterior_mean(P, corridor.tvt_grid)
    entropy = posterior_entropy(P)

    # (8) enforce PS continuity: decayed anchor so the first eval prediction
    #     connects to the known TVT at PS without distorting the far field.
    ps_val = float(wd.features["TVT_input"].iloc[ps_index])
    decay = np.exp(-np.arange(len(pmean)) / max(cfg.ps_anchor_decay, 1e-6))
    pmean = pmean + (ps_val - pmean[0]) * decay

    # (9) confidence-gated blend toward the marker prior where entropy is high
    if np.ptp(entropy) < 1e-9:
        ent_lo = ent_hi = float(entropy.reshape(-1)[0]) if entropy.size else 0.0
    else:
        ent_lo = cfg.ent_lo if cfg.ent_lo is not None else float(np.percentile(entropy, 25))
        ent_hi = cfg.ent_hi if cfg.ent_hi is not None else float(np.percentile(entropy, 75))
    pred = confidence_blend(pmean, prior_traj, entropy, ent_lo, ent_hi)
    return {"pred": pred, "posterior_mean": pmean, "entropy": entropy,
            "prior_traj": prior_traj}
