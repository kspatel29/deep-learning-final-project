from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Corridor:
    """A banded TVT search grid for one well's eval zone.

    ``tvt_grid`` is a uniform 1-D candidate-TVT axis (spacing ``bin_ft``).
    ``lo[i]`` / ``hi[i]`` are inclusive bin-index bounds into ``tvt_grid`` for
    eval row ``i`` (the band ``prior_traj[i] +/- band_ft`` intersected with the
    grid). The grid is kept TIGHT around the prior trajectory and CLIPPED to the
    verified typewell TVT range -- it is not expanded to span the whole typewell
    range (which is ~1200 ft on real wells vs a ~100 ft eval band).
    """

    tvt_grid: np.ndarray
    lo: np.ndarray
    hi: np.ndarray


def build_corridor(prior_traj, tvt_min, tvt_max, band_ft=40.0, bin_ft=0.25) -> Corridor:
    """Banded TVT grid around ``prior_traj``, clipped to ``[tvt_min, tvt_max]``.

    The global grid spans ``[max(tvt_min, prior.min - band), min(tvt_max,
    prior.max + band)]`` at ``bin_ft`` spacing. Because the eval-zone TVT is
    verified to stay within the typewell TVT range and the prior tracks it, this
    keeps the grid small (a few hundred bins) while still bounding candidates to
    physically reachable stratigraphy.
    """
    prior_traj = np.asarray(prior_traj, float)
    pmin = float(prior_traj.min())
    pmax = float(prior_traj.max())
    grid_lo = max(float(tvt_min), pmin - band_ft)
    grid_hi = min(float(tvt_max), pmax + band_ft)
    # Guard: never clip away the prior itself, and keep grid non-degenerate.
    grid_lo = min(grid_lo, pmin)
    grid_hi = max(grid_hi, pmax)
    if grid_hi <= grid_lo:
        grid_hi = grid_lo + bin_ft
    grid = np.arange(grid_lo, grid_hi + 0.5 * bin_ft, bin_ft)
    lo = np.searchsorted(grid, prior_traj - band_ft, side="left")
    hi = np.searchsorted(grid, prior_traj + band_ft, side="right") - 1
    lo = np.clip(lo, 0, len(grid) - 1)
    hi = np.clip(hi, 0, len(grid) - 1)
    # Ensure the band always contains the prior bin (hi >= lo).
    hi = np.maximum(hi, lo)
    return Corridor(grid, lo.astype(np.int64), hi.astype(np.int64))
