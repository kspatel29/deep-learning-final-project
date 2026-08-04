from __future__ import annotations
import hashlib
import numpy as np
from sklearn.model_selection import GroupKFold
from .io import WellData

def pad_id(wd: WellData) -> str:
    arr = wd.typewell[["TVT", "GR"]].round(4).to_numpy()
    return hashlib.sha1(np.ascontiguousarray(arr).tobytes()).hexdigest()

def pad_ids(wells: dict[str, WellData]) -> dict[str, str]:
    return {wid: pad_id(wd) for wid, wd in wells.items()}

def group_kfold_splits(wells, n_splits, rng):
    ids = list(wells.keys())
    rng.shuffle(ids)  # decorrelate fold assignment order
    groups = [pad_id(wells[w]) for w in ids]
    gkf = GroupKFold(n_splits=n_splits)
    out = []
    idx = np.arange(len(ids))
    for tr, va in gkf.split(idx, groups=groups):
        out.append(([ids[i] for i in tr], [ids[i] for i in va]))
    return out

def sample_virtual_ps(n_rows, rng, frac_low=0.14, frac_high=0.65) -> int:
    frac = rng.uniform(frac_low, frac_high)
    return max(1, int(frac * n_rows))

def real_ps_index(wd: WellData) -> int:
    return wd.ps_index

def eval_slice(n_rows: int, ps_index: int) -> np.ndarray:
    return np.arange(ps_index + 1, n_rows)
