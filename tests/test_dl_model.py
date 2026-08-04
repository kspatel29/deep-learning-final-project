import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")  # torch only available in the PACE env

from tvt.io import WellData
from tvt.dl_model import SeqResidualModel
from tvt.dl_dataset import WellResidualDataset, collate_wells
from tvt.features import build_features, compute_normalizer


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


def test_forward_shape():
    wf = build_features(_mk_well(), 40, surface=None)
    model = SeqResidualModel(wf.dim, channels=16, n_blocks=2)
    F = torch.from_numpy(wf.F).unsqueeze(0)
    out = model(F)
    assert out.shape == (1, wf.n_rows)


def test_zero_init_head_predicts_zero_residual():
    # zero-init head => residual == 0 everywhere => predictions == persistence
    wf = build_features(_mk_well(), 40, surface=None)
    model = SeqResidualModel(wf.dim, channels=16, n_blocks=2)
    model.eval()
    F = torch.from_numpy(wf.F).unsqueeze(0)
    out = model(F).detach().numpy()
    assert np.allclose(out, 0.0, atol=1e-6)


def test_modest_param_count():
    model = SeqResidualModel(91, channels=64, n_blocks=6)
    n = model.num_params()
    assert 50_000 < n < 2_000_000, f"unexpected param count {n}"


def test_pad_mask_zeros_padding():
    wf = build_features(_mk_well(n=120), 40, surface=None)
    model = SeqResidualModel(wf.dim, channels=16, n_blocks=2)
    F = torch.from_numpy(wf.F).unsqueeze(0)
    L = wf.n_rows
    Fpad = torch.zeros(1, L + 10, wf.dim)
    Fpad[:, :L] = F
    pad = torch.zeros(1, L + 10); pad[:, :L] = 1.0
    out = model(Fpad, pad_mask=pad)
    assert torch.allclose(out[:, L:], torch.zeros(1, 10), atol=1e-6)


def test_dataset_collate_padding_and_masks():
    wells = {f"w{i}": _mk_well(f"w{i}", n=100 + 20 * i, ps=30, seed=i) for i in range(3)}
    wfs = [build_features(wells[w], wells[w].ps_index, surface=None) for w in wells]
    norm = compute_normalizer(wfs)
    ds = WellResidualDataset(wells, list(wells), surface=None, normalizer=norm,
                             virtual_ps=False)
    batch = collate_wells([ds[i] for i in range(len(ds))])
    B, L, D = batch["F"].shape
    assert B == 3
    # pad rows have zero features and zero masks
    for i in range(B):
        n = int(batch["lengths"][i])
        assert torch.all(batch["pad_mask"][i, :n] == 1.0)
        assert torch.all(batch["pad_mask"][i, n:] == 0.0)
        assert torch.allclose(batch["F"][i, n:], torch.zeros(L - n, D))
        # eval mask is a subset of real rows
        assert torch.all(batch["eval_mask"][i] <= batch["pad_mask"][i])


def test_virtual_ps_varies_within_range():
    wells = {"w0": _mk_well("w0", n=1000, ps=200)}
    ds = WellResidualDataset(wells, ["w0"], surface=None, virtual_ps=True, seed=1,
                             min_ps=5, min_eval_rows=5)
    ps_seen = set()
    for _ in range(50):
        item = ds[0]
        # is_context sums to (ps+1); recover ps from context count
        ctx = int(item["eval_mask"].numel() - item["eval_mask"].sum().item())
        ps_seen.add(ctx - 1)
    assert len(ps_seen) > 1  # augmentation actually varies PS
    assert min(ps_seen) >= 5


def test_virtual_ps_never_past_real_ps_targets_finite():
    # Regression (NaN-loss bug): the flat baseline anchors at base =
    # TVT_input[ps], and TVT_input is KNOWN only on rows 0..real_ps (NaN past
    # it). A virtual PS sampled past real_ps made base -- and the target
    # residual TVT-base -- all-NaN, which poisoned the masked Huber loss while
    # F stayed finite (nan_to_num) and smoothness looked fine. Here real_ps is
    # only 0.2*n, so the old [0.14, 0.65]*n sampler routinely overran it.
    real_ps = 200
    wells = {"w0": _mk_well("w0", n=1000, ps=real_ps)}
    # real wells also carry NaN GR rows; they must not break finiteness either
    wells["w0"].features.loc[[300, 500, 700], "GR"] = np.nan
    wfs = [build_features(wells["w0"], real_ps, surface=None)]
    norm = compute_normalizer(wfs)
    ds = WellResidualDataset(wells, ["w0"], surface=None, normalizer=norm,
                             virtual_ps=True, seed=3, min_ps=5, min_eval_rows=5)
    model = SeqResidualModel(wfs[0].dim, channels=16, n_blocks=2)
    for _ in range(50):
        item = ds[0]
        ps = int(item["eval_mask"].numel() - item["eval_mask"].sum().item()) - 1
        assert ps <= real_ps, f"virtual ps {ps} past real_ps {real_ps}"
        assert torch.isfinite(item["F"]).all()
        assert torch.isfinite(item["target"]).all()
    # a full forward + masked loss over a collated batch must be finite
    batch = collate_wells([ds[0] for _ in range(4)])
    resid = model(batch["F"], pad_mask=batch["pad_mask"])
    emask = batch["eval_mask"]
    diff = (resid - batch["target"]) * emask
    loss = (diff ** 2 * emask).sum() / emask.sum().clamp_min(1.0)
    assert torch.isfinite(loss).all()
