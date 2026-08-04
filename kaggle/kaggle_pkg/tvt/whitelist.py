from __future__ import annotations
from typing import Iterable

HORIZONTAL_FEATURES: list[str] = ["MD", "X", "Y", "Z", "GR", "TVT_input"]
# The 6 parallel geological marker-elevation columns (subsea elevation of each
# formation top at every MD sample). They ARE the target in other coordinates
# (TVT = marker - Z + per-well const) and are absent from test wells, so they
# must never enter a per-well feature matrix. They may be pooled from OTHER
# train wells to build the offset-well structural surface (a legitimate,
# training-data-derived artifact) -- see prior.fit_marker_surface.
MARKER_COLUMNS: list[str] = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
LEAKAGE_COLUMNS: list[str] = MARKER_COLUMNS + ["TVT"]

def assert_no_leakage(columns: Iterable[str]) -> None:
    cols = set(columns)
    bad = cols.intersection(LEAKAGE_COLUMNS)
    if bad:
        raise ValueError(f"Leakage columns present in feature set: {sorted(bad)}")
