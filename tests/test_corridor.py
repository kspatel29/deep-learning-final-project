import numpy as np
from tvt.corridor import build_corridor


def test_grid_bin_spacing_and_clip_to_typewell():
    # prior sits inside [tvt_min, tvt_max]; grid stays clipped to that range.
    c = build_corridor(np.array([100.0, 101.0]), tvt_min=90.0, tvt_max=110.0,
                       band_ft=5.0, bin_ft=0.25)
    assert np.isclose(c.tvt_grid[1] - c.tvt_grid[0], 0.25)
    assert c.tvt_grid[0] >= 90.0 - 1e-9
    assert c.tvt_grid[-1] <= 110.0 + 1e-9
    # tight around prior: does not span far past prior +/- band
    assert c.tvt_grid[0] <= 95.0 and c.tvt_grid[-1] >= 106.0


def test_grid_does_not_expand_to_full_typewell_range():
    # Typewell range is huge (1000 ft) but prior band is ~10 ft: grid must stay tight.
    c = build_corridor(np.array([500.0, 505.0]), tvt_min=0.0, tvt_max=1000.0,
                       band_ft=20.0, bin_ft=0.5)
    span = c.tvt_grid[-1] - c.tvt_grid[0]
    assert span < 100.0  # NOT ~1000 ft


def test_band_tracks_prior():
    c = build_corridor(np.array([100.0, 105.0]), tvt_min=90.0, tvt_max=115.0,
                       band_ft=2.0, bin_ft=0.5)
    lo0, hi0 = c.tvt_grid[c.lo[0]], c.tvt_grid[c.hi[0]]
    lo1, hi1 = c.tvt_grid[c.lo[1]], c.tvt_grid[c.hi[1]]
    assert lo0 <= 98.0 + 1e-9 and hi0 >= 102.0 - 1e-9
    assert lo1 <= 103.0 + 1e-9 and hi1 >= 107.0 - 1e-9
