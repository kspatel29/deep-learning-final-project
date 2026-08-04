from __future__ import annotations
import glob, os
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .whitelist import HORIZONTAL_FEATURES, MARKER_COLUMNS, assert_no_leakage

# Local (Windows) default; override on any machine with env var ROGII_DATA_ROOT
# (on PACE: ROGII_DATA_ROOT=~/scratch/rogii/data).
DEFAULT_DATA_ROOT = r"C:\Users\Kush2\Desktop\GATech\DL\Project\rogii-wellbore-geology-prediction-data"

def data_root() -> str:
    return os.path.expanduser(os.environ.get("ROGII_DATA_ROOT", DEFAULT_DATA_ROOT))

@dataclass
class WellData:
    well_id: str
    features: pd.DataFrame
    tvt_true: np.ndarray | None
    typewell: pd.DataFrame
    ps_index: int
    n_rows: int
    # Offset-well marker elevations (ANCC ...), aligned to `features` rows.
    # Present for train wells, None for test wells. Held SEPARATELY from
    # `features` so the whitelist leakage guard on the feature matrix is intact:
    # these are only ever pooled from OTHER wells to build the spatial surface.
    tops: pd.DataFrame | None = None

def _last_context_index(tvt_input: pd.Series) -> int:
    valid = tvt_input.notna().to_numpy().nonzero()[0]
    if valid.size == 0:
        return -1
    return int(valid.max())

def load_well(hz_path: str, tw_path: str) -> WellData:
    well_id = os.path.basename(hz_path).split("__")[0]
    hz = pd.read_csv(hz_path).sort_values("MD").reset_index(drop=True)
    features = hz[[c for c in HORIZONTAL_FEATURES if c in hz.columns]].copy()
    # Test wells may already lack TVT_input's companions; ensure whitelist columns exist.
    for c in HORIZONTAL_FEATURES:
        if c not in features.columns:
            features[c] = np.nan
    features = features[HORIZONTAL_FEATURES]
    assert_no_leakage(features.columns)
    tvt_true = hz["TVT"].to_numpy(dtype=float) if "TVT" in hz.columns else None
    tops = hz[MARKER_COLUMNS].copy() if all(c in hz.columns for c in MARKER_COLUMNS) else None
    tw = pd.read_csv(tw_path)[["TVT", "GR"]].dropna(subset=["GR"]).sort_values("TVT").reset_index(drop=True)
    ps_index = _last_context_index(features["TVT_input"])
    return WellData(well_id, features, tvt_true, tw, ps_index, len(features), tops=tops)

def load_dataset(root: str, split: str) -> dict[str, WellData]:
    folder = os.path.join(root, split)
    out: dict[str, WellData] = {}
    for hz_path in sorted(glob.glob(os.path.join(folder, "*__horizontal_well.csv"))):
        wid = os.path.basename(hz_path).split("__")[0]
        tw_path = os.path.join(folder, f"{wid}__typewell.csv")
        out[wid] = load_well(hz_path, tw_path)
    return out
