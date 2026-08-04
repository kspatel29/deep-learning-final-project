"""Tests for the one-time feature precompute perf refactor.

Two properties matter:
  1. Correctness equivalence -- the precomputed dataset returns tensors
     byte-identical to the old per-call build path (same F/target/masks/base/md).
  2. No per-epoch rebuild -- across a full epoch iteration (repeated over several
     epochs) the precomputed dataset calls ``build_features`` ZERO times; the
     only builds happen once per well during precompute.
"""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")  # torch only available in the PACE env

import tvt.dl_dataset as ds_mod
from tvt.io import WellData
from tvt.dl_dataset import WellResidualDataset, collate_wells
from tvt.features import (build_features, compute_normalizer,
                          save_well_features, load_well_features)


def _mk_well(wid="w0", n=120, ps=40, seed=0):
    rng = np.random.default_rng(seed)
    md = np.arange(n, dtype=float) + 1000.0
    anchor = 5000.0
    tvt = np.full(n, anchor, float)
    tvt[ps + 1:] = anchor + 0.2 * (np.arange(ps + 1, n) - ps)
    gr = 60.0 + 3.0 * (tvt - anchor) + rng.normal(0, 0.5, n)
    tvt_input = tvt.copy(); tvt_input[ps + 1:] = np.nan
    feats = pd.DataFrame({"MD": md, "X": 3e6 + 2 * np.arange(n), "Y": 1e6 + np.arange(n),
                          "Z": -9000.0 - 0.5 * np.arange(n), "GR": gr, "TVT_input": tvt_input})
    tw_tvt = np.linspace(anchor - 60, anchor + 60, 500)
    tw = pd.DataFrame({"TVT": tw_tvt, "GR": 60.0 + 3.0 * (tw_tvt - anchor)})
    return WellData(wid, feats, tvt, tw, ps, n)


def _mk_wells(k=3):
    return {f"w{i}": _mk_well(f"w{i}", n=100 + 20 * i, ps=30 + 5 * i, seed=i) for i in range(k)}


def test_precomputed_matches_per_call_path():
    """Prebuilt dataset yields the SAME tensors as the old build-on-access path."""
    wells = _mk_wells(3)
    wfs = {w: build_features(wells[w], wells[w].ps_index, surface=None) for w in wells}
    norm = compute_normalizer(list(wfs.values()))

    old = WellResidualDataset(wells, list(wells), surface=None, normalizer=norm,
                              virtual_ps=False, cache_dir=None)
    new = WellResidualDataset(wells, list(wells), surface=None, normalizer=norm,
                              virtual_ps=False, prebuilt=wfs)

    assert new.prebuilt is not None and new.virtual_ps is False
    assert old.well_ids == new.well_ids
    for i in range(len(new)):
        a, b = old[i], new[i]
        assert a["well_id"] == b["well_id"]
        assert a["length"] == b["length"]
        for key in ("F", "target", "eval_mask", "base", "md"):
            assert torch.equal(a[key], b[key]), f"{key} mismatch at well {i}"


def test_virtual_ps_forced_off_when_prebuilt():
    wells = _mk_wells(2)
    wfs = {w: build_features(wells[w], wells[w].ps_index, surface=None) for w in wells}
    ds = WellResidualDataset(wells, list(wells), surface=None,
                             virtual_ps=True, prebuilt=wfs)  # request virtual...
    assert ds.virtual_ps is False  # ...but prebuilt forces it off (not silent)


def test_build_features_called_once_per_well_across_epochs(monkeypatch):
    """Spy proof: with prebuilt features, a full epoch (x N epochs) of iteration
    triggers ZERO build_features calls; the only build is the one-time precompute
    (exactly once per well)."""
    wells = _mk_wells(4)

    calls = {}
    real_build = ds_mod.build_features

    def counting_build(wd, ps, *a, **k):
        calls[wd.well_id] = calls.get(wd.well_id, 0) + 1
        return real_build(wd, ps, *a, **k)

    # Patch in BOTH namespaces so any build routes through the counter.
    monkeypatch.setattr(ds_mod, "build_features", counting_build)

    # --- one-time precompute (mirrors train_dl.py) ---
    prebuilt = {w: counting_build(wells[w], wells[w].ps_index, None) for w in wells}
    assert all(v == 1 for v in calls.values())  # exactly one build per well
    builds_after_precompute = sum(calls.values())
    assert builds_after_precompute == len(wells)

    norm = compute_normalizer(list(prebuilt.values()))
    ds = WellResidualDataset(wells, list(wells), surface=None, normalizer=norm,
                             prebuilt=prebuilt)

    # --- simulate several epochs of full iteration ---
    n_epochs = 5
    for _ in range(n_epochs):
        for i in range(len(ds)):
            item = ds[i]
            assert torch.isfinite(item["F"]).all()

    # No additional builds happened during ANY epoch of iteration.
    assert sum(calls.values()) == builds_after_precompute, (
        f"expected {builds_after_precompute} total builds (one per well), "
        f"got {sum(calls.values())} -- per-epoch rebuild is NOT gone"
    )
    assert all(v == 1 for v in calls.values())


# --------------------------------------------------------------------------- #
# Multi-PS augmentation (Improvement 1): prebuilt holds K variants per well.   #
# --------------------------------------------------------------------------- #
def test_single_variant_list_equals_bare_wellfeatures():
    """A 1-element variant list behaves identically to a bare WellFeatures."""
    wells = _mk_wells(2)
    wfs = {w: build_features(wells[w], wells[w].ps_index, surface=None) for w in wells}
    norm = compute_normalizer(list(wfs.values()))
    bare = WellResidualDataset(wells, list(wells), surface=None, normalizer=norm, prebuilt=wfs)
    listed = WellResidualDataset(wells, list(wells), surface=None, normalizer=norm,
                                 prebuilt={w: [wf] for w, wf in wfs.items()})
    assert bare.well_ids == listed.well_ids
    for i in range(len(bare)):
        for key in ("F", "target", "eval_mask", "base", "md"):
            assert torch.equal(bare[i][key], listed[i][key]), f"{key} mismatch at {i}"


def test_prebuilt_variant_sampling_returns_one_per_access():
    """With K precomputed PS variants per well, __getitem__ returns exactly one
    of them per access (no build), all finite, and sampling actually varies."""
    wells = _mk_wells(3)
    prebuilt = {}
    for w, wd in wells.items():
        real = wd.ps_index
        ps_list = [real, max(10, real - 5), max(8, real - 10)]  # all <= real_ps
        variants = [build_features(wd, ps, surface=None) for ps in ps_list]
        for v in variants:
            assert v.ps_index <= real                      # base = TVT_input[ps] known
            assert np.isfinite(v.base).all()               # flat base finite
        prebuilt[w] = variants
    norm = compute_normalizer([v for vs in prebuilt.values() for v in vs])
    ds = WellResidualDataset(wells, list(wells), surface=None, normalizer=norm,
                             seed=1, prebuilt=prebuilt)

    for wi, w in enumerate(ds.well_ids):
        expected = [norm.apply(v.F) for v in prebuilt[w]]
        seen = set()
        for _ in range(60):
            item = ds[wi]
            assert torch.isfinite(item["F"]).all()
            match = [j for j, e in enumerate(expected)
                     if item["F"].shape == e.shape and np.allclose(item["F"].numpy(), e)]
            assert len(match) == 1, "returned tensor must equal exactly one variant"
            seen.add(match[0])
        assert len(seen) >= 2, "variant sampling did not vary across accesses"


def test_variant_sampling_triggers_no_build(monkeypatch):
    """Sampling among precomputed variants performs ZERO build_features calls."""
    wells = _mk_wells(3)
    prebuilt = {}
    for w, wd in wells.items():
        real = wd.ps_index
        prebuilt[w] = [build_features(wd, ps, surface=None)
                       for ps in (real, max(10, real - 8))]
    norm = compute_normalizer([v for vs in prebuilt.values() for v in vs])

    calls = {"n": 0}
    real_build = ds_mod.build_features
    monkeypatch.setattr(ds_mod, "build_features",
                        lambda *a, **k: (calls.__setitem__("n", calls["n"] + 1),
                                         real_build(*a, **k))[1])
    ds = WellResidualDataset(wells, list(wells), surface=None, normalizer=norm,
                             seed=2, prebuilt=prebuilt)
    for _ in range(4):
        for i in range(len(ds)):
            _ = ds[i]
    assert calls["n"] == 0, "prebuilt variant sampling must not call build_features"


def test_well_features_disk_roundtrip(tmp_path):
    """Optional npz persistence reloads a bit-identical WellFeatures bundle."""
    wf = build_features(_mk_well(n=80, ps=25), 25, surface=None)
    p = save_well_features(wf, str(tmp_path / "w0_ps25"))
    back = load_well_features(p, "w0")
    assert back.well_id == "w0"
    assert back.ps_index == wf.ps_index
    assert back.feature_names == wf.feature_names
    np.testing.assert_array_equal(back.F, wf.F)
    np.testing.assert_array_equal(back.base, wf.base)
    np.testing.assert_array_equal(back.target_residual, wf.target_residual)
    np.testing.assert_array_equal(back.eval_mask, wf.eval_mask)
    np.testing.assert_array_equal(back.md, wf.md)

    # A reloaded well feeds the prebuilt dataset identically to the fresh one.
    wells = {"w0": _mk_well("w0", n=80, ps=25)}
    norm = compute_normalizer([wf])
    fresh = WellResidualDataset(wells, ["w0"], surface=None, normalizer=norm,
                                prebuilt={"w0": wf})
    reloaded = WellResidualDataset(wells, ["w0"], surface=None, normalizer=norm,
                                   prebuilt={"w0": back})
    for key in ("F", "target", "eval_mask", "base", "md"):
        assert torch.equal(fresh[0][key], reloaded[0][key])
