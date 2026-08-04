"""Tests for the cross-attention residual variant (``--model xattn``).

Properties checked:
  1. Forward returns a finite ``[B, L]`` residual (incl. NaN-GR wells).
  2. Zero-init head -> residual == 0 at init (== persistence, like the CNN model).
  3. The window attend-mask is exactly ``|tok_rel - center| <= window`` AND real
     token -- a row cannot attend outside its TVT window.
  4. Attention actually respects that mask: a masked typewell token contributes
     nothing to the output (perturbing masked mem leaves the output unchanged),
     while an in-window token does contribute.
  5. Typewell tokens flow through the precompute path (collate pads them + builds
     tw_mask) with ZERO per-epoch rebuild.
  6. The CNN path is untouched: build_features with default args carries no tokens
     and SeqResidualModel still works.
"""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

import tvt.dl_dataset as ds_mod
from tvt.io import WellData
from tvt.dl_model import SeqResidualModel, XAttnResidualModel, CrossAttnLayer
from tvt.dl_dataset import WellResidualDataset, collate_wells
from tvt.features import build_features, build_typewell_tokens, compute_normalizer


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


def _xattn_item(wf, norm=None):
    """Tensors for a single-well forward (F, tw_tokens, tw_mask, base)."""
    F = norm.apply(wf.F) if norm is not None else wf.F
    Ft = torch.from_numpy(np.ascontiguousarray(F.astype(np.float32))).unsqueeze(0)
    tok = torch.from_numpy(np.ascontiguousarray(wf.tw_tokens.astype(np.float32))).unsqueeze(0)
    twm = torch.ones(1, tok.shape[1])
    base = torch.from_numpy(wf.base.astype(np.float32)).unsqueeze(0)
    return Ft, tok, twm, base


# --------------------------------------------------------------------------- #
# 1. forward shape + finiteness (incl. NaN-GR wells)                          #
# --------------------------------------------------------------------------- #
def test_xattn_forward_shape_and_finite():
    wf = build_features(_mk_well(), 40, surface=None, build_tw_tokens=True)
    assert wf.tw_tokens is not None and wf.tw_tokens.shape[1] == 2
    model = XAttnResidualModel(wf.dim, d_model=32, n_heads=4, n_layers=2, window_ft=120.0)
    Ft, tok, twm, base = _xattn_item(wf)
    out = model(Ft, tok, twm, base)
    assert out.shape == (1, wf.n_rows)
    assert torch.isfinite(out).all()


def test_xattn_finite_with_nan_gr():
    wd = _mk_well(n=200, ps=60)
    wd.features.loc[[80, 120, 150, 199], "GR"] = np.nan
    wf = build_features(wd, 60, surface=None, build_tw_tokens=True)
    model = XAttnResidualModel(wf.dim, d_model=32, n_heads=4, n_layers=2, window_ft=120.0)
    Ft, tok, twm, base = _xattn_item(wf)
    out = model(Ft, tok, twm, base)
    assert torch.isfinite(out).all()


def test_xattn_finite_when_window_excludes_all_tokens():
    """A tiny window that excludes every token must not NaN (all-masked softmax)."""
    wf = build_features(_mk_well(), 40, surface=None, build_tw_tokens=True)
    # window smaller than the nearest token offset -> some rows may see no token
    model = XAttnResidualModel(wf.dim, d_model=32, n_heads=4, n_layers=2, window_ft=0.0)
    Ft, tok, twm, base = _xattn_item(wf)
    out = model(Ft, tok, twm, base)
    assert torch.isfinite(out).all()


# --------------------------------------------------------------------------- #
# 2. zero-init head => persistence floor at init                              #
# --------------------------------------------------------------------------- #
def test_xattn_zero_init_head_predicts_zero_residual():
    wf = build_features(_mk_well(), 40, surface=None, build_tw_tokens=True)
    model = XAttnResidualModel(wf.dim, d_model=32, n_heads=4, n_layers=2, window_ft=120.0)
    model.eval()
    Ft, tok, twm, base = _xattn_item(wf)
    out = model(Ft, tok, twm, base).detach().numpy()
    assert np.allclose(out, 0.0, atol=1e-6)


# --------------------------------------------------------------------------- #
# 3. window mask is EXACTLY |tok_rel - center| <= window AND real token        #
# --------------------------------------------------------------------------- #
def test_attend_mask_matches_window_rule():
    model = XAttnResidualModel(12, d_model=16, n_heads=4, n_layers=1, window_ft=25.0)
    B, L, T = 1, 4, 7
    # token TVT-rel offsets straddling the +/-25 window boundary
    rel = torch.tensor([[-40., -25., -10., 0., 10., 25., 40.]])       # [1, T]
    gr = torch.zeros(B, T)
    tok = torch.stack([rel, gr], dim=-1)                              # [1, T, 2]
    twm = torch.ones(B, T)
    base = torch.full((B, L), 5000.0)                                 # flat -> center_rel = 0
    valid = model.attend_mask(tok, twm, base)                         # [1, L, T]
    expected = (rel.abs() <= 25.0)                                    # [1, T]
    for r in range(L):
        assert torch.equal(valid[0, r], expected[0]), f"row {r} mask wrong"
    # a padded token is never attendable regardless of window
    twm2 = twm.clone(); twm2[0, 3] = 0.0                              # mask the |rel|=0 token
    valid2 = model.attend_mask(tok, twm2, base)
    assert not valid2[0, :, 3].any()


# --------------------------------------------------------------------------- #
# 4. attention actually respects the mask (masked token contributes nothing)   #
# --------------------------------------------------------------------------- #
def test_cross_attn_layer_ignores_masked_tokens():
    """Perturbing masked memory rows leaves the layer output unchanged; perturbing
    a valid row changes it. (Pure attention -- no cross-token conv mixing here.)"""
    torch.manual_seed(0)
    layer = CrossAttnLayer(d_model=16, n_heads=4, dropout=0.0).eval()
    B, L, T, d = 2, 5, 6, 16
    x = torch.randn(B, L, d)
    mem = torch.randn(B, T, d)
    valid = torch.ones(B, L, T, dtype=torch.bool)
    valid[:, :, 4:] = False                                           # tokens 4,5 masked for all rows
    with torch.no_grad():
        out0 = layer(x, mem, valid)
        mem_masked = mem.clone(); mem_masked[:, 4:] += 10.0           # perturb only masked tokens
        out_masked = layer(x, mem_masked, valid)
        assert torch.allclose(out0, out_masked, atol=1e-6), "masked tokens leaked into output"
        mem_valid = mem.clone(); mem_valid[:, 0] += 10.0              # perturb a valid token
        out_valid = layer(x, mem_valid, valid)
        assert not torch.allclose(out0, out_valid, atol=1e-4), "valid token had no effect"


def test_cross_attn_all_masked_row_is_finite_and_zero_context():
    layer = CrossAttnLayer(d_model=16, n_heads=4, dropout=0.0).eval()
    B, L, T, d = 1, 3, 4, 16
    x = torch.zeros(B, L, d)
    mem = torch.randn(B, T, d)
    valid = torch.ones(B, L, T, dtype=torch.bool)
    valid[:, 1, :] = False                                           # row 1 attends to nothing
    with torch.no_grad():
        out = layer(x, mem, valid)
    assert torch.isfinite(out).all()


# --------------------------------------------------------------------------- #
# 5. token precompute flows through collate with zero rebuild                  #
# --------------------------------------------------------------------------- #
def test_collate_pads_tokens_and_builds_tw_mask():
    wells = _mk_wells(3)
    wfs = {w: build_features(wells[w], wells[w].ps_index, surface=None, build_tw_tokens=True)
           for w in wells}
    norm = compute_normalizer(list(wfs.values()))
    ds = WellResidualDataset(wells, list(wells), surface=None, normalizer=norm, prebuilt=wfs)
    batch = collate_wells([ds[i] for i in range(len(ds))])
    assert "tw_tokens" in batch and "tw_mask" in batch
    B, T, C = batch["tw_tokens"].shape
    assert B == 3 and C == 2
    assert batch["tw_mask"].shape == (B, T)
    # tw_mask marks real tokens; padded token rows are zero
    for i, w in enumerate(ds.well_ids):
        t = wfs[w].tw_tokens.shape[0]
        assert torch.all(batch["tw_mask"][i, :t] == 1.0)
        assert torch.all(batch["tw_mask"][i, t:] == 0.0)
        assert torch.allclose(batch["tw_tokens"][i, t:], torch.zeros(T - t, C))
    # a full xattn forward over the padded batch is finite
    model = XAttnResidualModel(wfs[ds.well_ids[0]].dim, d_model=32, n_heads=4, n_layers=2)
    out = model(batch["F"], batch["tw_tokens"], batch["tw_mask"], batch["base"],
                pad_mask=batch["pad_mask"])
    assert out.shape == batch["F"].shape[:2]
    assert torch.isfinite(out).all()
    # padded lateral rows -> zero residual
    for i in range(B):
        n = int(batch["lengths"][i])
        assert torch.allclose(out[i, n:], torch.zeros(out.shape[1] - n), atol=1e-6)


def test_token_precompute_no_rebuild(monkeypatch):
    wells = _mk_wells(4)
    calls = {"n": 0}
    real_build = ds_mod.build_features
    monkeypatch.setattr(ds_mod, "build_features",
                        lambda *a, **k: (calls.__setitem__("n", calls["n"] + 1),
                                         real_build(*a, **k))[1])
    prebuilt = {w: build_features(wells[w], wells[w].ps_index, surface=None,
                                  build_tw_tokens=True) for w in wells}  # not via ds_mod -> not counted
    norm = compute_normalizer(list(prebuilt.values()))
    ds = WellResidualDataset(wells, list(wells), surface=None, normalizer=norm, prebuilt=prebuilt)
    for _ in range(4):
        for i in range(len(ds)):
            item = ds[i]
            assert "tw_tokens" in item
            assert torch.isfinite(item["tw_tokens"]).all()
    assert calls["n"] == 0, "prebuilt token path must not call build_features"


# --------------------------------------------------------------------------- #
# 6. CNN path untouched                                                        #
# --------------------------------------------------------------------------- #
def test_cnn_path_carries_no_tokens_and_still_works():
    wf = build_features(_mk_well(), 40, surface=None)              # default: no tokens
    assert wf.tw_tokens is None
    model = SeqResidualModel(wf.dim, channels=16, n_blocks=2)
    F = torch.from_numpy(wf.F).unsqueeze(0)
    out = model(F)
    assert out.shape == (1, wf.n_rows)
    # collate without tokens produces no token keys (backward compatible)
    wells = _mk_wells(2)
    wfs = {w: build_features(wells[w], wells[w].ps_index, surface=None) for w in wells}
    norm = compute_normalizer(list(wfs.values()))
    ds = WellResidualDataset(wells, list(wells), surface=None, normalizer=norm, prebuilt=wfs)
    batch = collate_wells([ds[i] for i in range(len(ds))])
    assert "tw_tokens" not in batch and "tw_mask" not in batch


# --------------------------------------------------------------------------- #
# token builder crop + never-empty guarantee                                   #
# --------------------------------------------------------------------------- #
def test_build_typewell_tokens_crop_and_nonempty():
    tvt = np.linspace(4000.0, 6000.0, 2001)                       # +/-1000 ft around base
    gr = 50.0 + 0.01 * (tvt - 5000.0)
    tok = build_typewell_tokens(tvt, gr, base_const=5000.0, crop_ft=300.0)
    assert tok.shape[1] == 2
    assert np.all(np.abs(tok[:, 0]) <= 300.0 + 1e-6)              # cropped to window
    assert tok.shape[0] > 1
    # crop that excludes everything -> nearest token kept (never empty)
    tok2 = build_typewell_tokens(np.array([5400.0, 5500.0]), np.array([1.0, 2.0]),
                                 base_const=5000.0, crop_ft=100.0)
    assert tok2.shape[0] == 1
    assert np.isfinite(tok2).all()
