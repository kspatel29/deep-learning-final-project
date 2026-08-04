"""Torch Dataset + collate for the residual-drift model.

Each item is one well rendered at a (possibly virtual) PS index into:
  * ``F``        [L, D]  normalized per-MD feature matrix
  * ``target``   [L]     residual target (TVT - base); 0 where unknown
  * ``eval_mask``[L]     True on the eval zone (loss is computed here only)
  * ``base``     [L]     flat persistence baseline (for reconstructing TVT)
  * ``md``       [L]     MD axis (for the smoothness penalty spacing)

Variable-length wells are padded per batch; a ``pad_mask`` marks real rows.
Virtual-PS augmentation resamples PS in [0.14, 0.65] * n_rows each epoch
(``tvt.cv.sample_virtual_ps``); validation uses the real PS.
"""
from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import Dataset

from .io import WellData
from .cv import sample_virtual_ps, real_ps_index
from .features import build_features, cached_value_curve, Normalizer, WellFeatures
from .prior import SpatialPrior


class WellResidualDataset(Dataset):
    """Torch Dataset over per-well residual features.

    Two modes:
      * build-on-access (``prebuilt=None``): each ``__getitem__`` calls
        ``build_features`` at a (possibly virtual) PS. Kept for backward compat.
      * precomputed (``prebuilt={well_id: WellFeatures | list[WellFeatures]}``):
        features are built ONCE up front by the caller and passed in;
        ``__getitem__`` only normalizes + tensorizes them. ZERO
        ``build_features`` calls in the training loop -- this is the perf path
        used by ``train_dl.py``. In-training virtual PS is forced off. Multi-PS
        augmentation is achieved WITHOUT any in-loop build: the caller precomputes
        several PS variants per well (a list of WellFeatures) and ``__getitem__``
        SAMPLES one variant per access with the dataset's seeded RNG. A bare
        WellFeatures value is treated as a single-variant list (backward compat).
    """

    def __init__(self, wells: dict[str, WellData], well_ids: list[str],
                 surface: SpatialPrior | None, *, normalizer: Normalizer | None = None,
                 virtual_ps: bool = False, seed: int = 0,
                 half_width_ft: float = 40.0, offset_step_ft: float = 1.0,
                 use_heel_residual: bool = True, cache_dir: str | None = None,
                 min_eval_rows: int = 5, min_ps: int = 5,
                 gr_scales=(0.0,),
                 prebuilt: "dict[str, WellFeatures | list[WellFeatures]] | None" = None):
        self.wells = wells
        self.surface = surface
        self.normalizer = normalizer
        # Normalize prebuilt values to lists so __getitem__ can sample a variant
        # uniformly (a single WellFeatures -> a 1-element list = current behavior).
        if prebuilt is not None:
            self.prebuilt = {w: (v if isinstance(v, list) else [v]) for w, v in prebuilt.items()}
        else:
            self.prebuilt = None
        # Prebuilt features are fixed at their precomputed PS values, so in-loop
        # virtual-PS augmentation is incompatible with them -- force it off (don't
        # silently ignore a mismatched request). Multi-PS diversity instead comes
        # from sampling among the precomputed variants.
        self.virtual_ps = False if prebuilt is not None else virtual_ps
        self.half_width_ft = half_width_ft
        self.offset_step_ft = offset_step_ft
        self.gr_scales = gr_scales
        self.use_heel_residual = use_heel_residual
        self.cache_dir = cache_dir
        self.min_eval_rows = min_eval_rows
        self.min_ps = min_ps
        self._rng = np.random.default_rng(seed)
        # keep only wells with usable context + eval at the real PS
        self.well_ids = [w for w in well_ids
                         if wells[w].tvt_true is not None
                         and wells[w].ps_index >= min_ps
                         and (wells[w].n_rows - wells[w].ps_index - 1) >= min_eval_rows]

    def __len__(self) -> int:
        return len(self.well_ids)

    def _choose_ps(self, wd: WellData) -> int:
        if not self.virtual_ps:
            return real_ps_index(wd)
        # The flat baseline anchors at base = TVT_input[ps], and TVT_input is
        # KNOWN only on the context rows (0..real_ps) -- it is NaN on the eval
        # zone. A virtual PS past real_ps therefore makes base (and the target
        # residual TVT - base) all-NaN, poisoning the Huber loss. Constrain the
        # virtual PS to the known-TVT_input window [min_ps, real_ps].
        real_ps = real_ps_index(wd)
        hi = min(real_ps, wd.n_rows - self.min_eval_rows - 1)
        lo = self.min_ps
        if hi < lo:
            return real_ps
        for _ in range(8):
            ps = sample_virtual_ps(wd.n_rows, self._rng)
            if lo <= ps <= hi:
                return ps
        # every draw fell outside the valid window -> sample uniformly within it
        return int(self._rng.integers(lo, hi + 1))

    def _build_features(self, i: int) -> WellFeatures:
        wd = self.wells[self.well_ids[i]]
        ps = self._choose_ps(wd)
        # Reuse the cached value-cost curve only on the fixed-real-PS,
        # single-scale path; virtual PS shifts the base and multi-scale changes
        # the block width, so both recompute on the fly (one cheap op). The cache
        # stores only the single-scale curve, so never feed it to a multi-scale
        # build (that would silently drop the extra scales).
        single_scale = all((s is None or float(s) <= 0) for s in self.gr_scales)
        vcurve = None
        if not self.virtual_ps and self.cache_dir is not None and single_scale:
            vcurve = cached_value_curve(wd, ps, self.cache_dir,
                                        half_width_ft=self.half_width_ft,
                                        offset_step_ft=self.offset_step_ft)
        return build_features(wd, ps, self.surface,
                              half_width_ft=self.half_width_ft,
                              offset_step_ft=self.offset_step_ft,
                              use_heel_residual=self.use_heel_residual,
                              gr_scales=self.gr_scales,
                              value_curve=vcurve)

    def _to_item(self, wf: WellFeatures) -> dict:
        """Normalize + tensorize a WellFeatures. Cheap; no build_features here."""
        F = wf.F
        if self.normalizer is not None:
            F = self.normalizer.apply(F)
        target = np.where(wf.eval_mask, wf.target_residual, 0.0).astype(np.float32)
        # Backstop: an unexpected non-finite residual on the eval zone would
        # poison the masked Huber loss (NaN.sum() == NaN). The eval-zone target
        # must be finite; the root guard is the virtual-PS window in _choose_ps.
        target = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        item = {
            "well_id": wf.well_id,
            "F": torch.from_numpy(np.ascontiguousarray(F)),
            "target": torch.from_numpy(target),
            "eval_mask": torch.from_numpy(wf.eval_mask.astype(np.float32)),
            "base": torch.from_numpy(wf.base.astype(np.float32)),
            "md": torch.from_numpy(wf.md.astype(np.float32)),
            "length": wf.n_rows,
        }
        # Cross-attention path: carry the precomputed typewell tokens (fixed per
        # variant -> no rebuild here). Absent for the CNN path.
        if wf.tw_tokens is not None:
            item["tw_tokens"] = torch.from_numpy(np.ascontiguousarray(wf.tw_tokens.astype(np.float32)))
            item["n_tokens"] = int(wf.tw_tokens.shape[0])
        return item

    def __getitem__(self, i: int) -> dict:
        if self.prebuilt is not None:
            # Precomputed path: features already built once by the caller; skip
            # build_features entirely (the whole point of this refactor). Multi-PS
            # augmentation = sample one of the precomputed variants (no build).
            variants = self.prebuilt[self.well_ids[i]]
            wf = variants[0] if len(variants) == 1 else variants[int(self._rng.integers(len(variants)))]
        else:
            wf = self._build_features(i)
        return self._to_item(wf)


def collate_wells(batch: list[dict]) -> dict:
    """Right-pad variable-length wells to the batch max; build a pad mask."""
    B = len(batch)
    L = max(b["length"] for b in batch)
    D = batch[0]["F"].shape[1]
    F = torch.zeros(B, L, D, dtype=torch.float32)
    target = torch.zeros(B, L, dtype=torch.float32)
    eval_mask = torch.zeros(B, L, dtype=torch.float32)
    base = torch.zeros(B, L, dtype=torch.float32)
    md = torch.zeros(B, L, dtype=torch.float32)
    pad_mask = torch.zeros(B, L, dtype=torch.float32)  # 1 = real row
    lengths = torch.zeros(B, dtype=torch.long)
    well_ids = []
    for i, b in enumerate(batch):
        n = b["length"]
        F[i, :n] = b["F"]
        target[i, :n] = b["target"]
        eval_mask[i, :n] = b["eval_mask"]
        base[i, :n] = b["base"]
        md[i, :n] = b["md"]
        pad_mask[i, :n] = 1.0
        lengths[i] = n
        well_ids.append(b["well_id"])
    out = {"F": F, "target": target, "eval_mask": eval_mask, "base": base,
           "md": md, "pad_mask": pad_mask, "lengths": lengths, "well_ids": well_ids}
    # Cross-attention path: right-pad variable-length typewell token sets to the
    # batch max T and build tw_mask (1 = real token). Padded tokens are excluded
    # from attention by tw_mask, so their (zero) values never contribute.
    if "tw_tokens" in batch[0]:
        Tt = max(b["n_tokens"] for b in batch)
        C = batch[0]["tw_tokens"].shape[1]
        tw_tokens = torch.zeros(B, Tt, C, dtype=torch.float32)
        tw_mask = torch.zeros(B, Tt, dtype=torch.float32)
        for i, b in enumerate(batch):
            t = b["n_tokens"]
            tw_tokens[i, :t] = b["tw_tokens"]
            tw_mask[i, :t] = 1.0
        out["tw_tokens"] = tw_tokens
        out["tw_mask"] = tw_mask
    return out
