from __future__ import annotations
import numpy as np


def confidence_blend(tvt_hat, prior_traj, entropy, ent_lo, ent_hi):
    """Confidence-gated blend of the DP estimate toward a fallback trajectory.

    Where match entropy is low (``<= ent_lo``) trust the DP posterior mean;
    where high (``>= ent_hi``) fall back to ``prior_traj`` (marker prior /
    persistence). Weight on the fallback is
    ``w = clip((entropy - ent_lo)/(ent_hi - ent_lo), 0, 1)`` and the result is
    ``(1 - w) * tvt_hat + w * prior_traj``.
    """
    tvt_hat = np.asarray(tvt_hat, float)
    prior_traj = np.asarray(prior_traj, float)
    w = np.clip((np.asarray(entropy, float) - ent_lo) / max(ent_hi - ent_lo, 1e-9), 0.0, 1.0)
    return (1.0 - w) * tvt_hat + w * prior_traj
