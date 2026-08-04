"""Generate the Kaggle submission from a trained residual-drift checkpoint.

Given a checkpoint (from ``train_dl.py`` -- an all-data ``{tag}_all.pt`` model, or a
fold ``{tag}_fold{k}.pt`` model for a fast format check), this:

  1. Rebuilds the model from the checkpoint's ``in_dim`` + hyperparameters and loads
     its weights and the feature normalizer.
  2. Obtains the marker surface: uses the surface pickled in the checkpoint when
     present (all-data models save it); otherwise refits ``fit_marker_surface`` on
     ALL train wells (fold models predate the pickled surface). The surface never
     uses a TEST well's tops (test wells carry none) -> leakage-safe.
  3. For each TEST well, builds features at the REAL PS (last known ``TVT_input``),
     runs the model, and reconstructs ``TVT = base + residual`` over the eval-zone
     rows (every row where ``TVT_input`` is NaN).
  4. Writes ``submission.csv`` (``id,tvt`` with ``id = f"{well_id}_{row}"``) and
     VALIDATES: id set == ``sample_submission.csv`` exactly, no NaNs, and (unless
     relaxed) every TVT within the well's typewell TVT range.

Examples
--------
Final submission from the all-data model:
  ROGII_DATA_ROOT=~/scratch/rogii/data python scripts/make_submission.py \
      --ckpt ~/scratch/rogii/models/oofaug_all.pt --out submission.csv

Fast format check with an existing fold model (refits the surface from train):
  ROGII_DATA_ROOT=~/scratch/rogii/data python scripts/make_submission.py \
      --ckpt ~/scratch/rogii/models/oofaug_fold0.pt --out /tmp/sub_check.csv
"""
from __future__ import annotations
import argparse
import os
import numpy as np
import torch

from tvt.io import load_dataset, data_root
from tvt.prior import fit_marker_surface
from tvt.features import build_features, Normalizer
from tvt.dl_model import SeqResidualModel, XAttnResidualModel
from tvt.submission import (eval_row_indices, reconstruct_tvt,
                            build_submission_frame, validate_submission)
import pandas as pd


def _parse_gr_scales(val) -> list[float]:
    scales = [float(s) for s in str(val).split(",") if str(s).strip() != ""]
    return scales if scales else [0.0]


def resolve_config(ckpt: dict) -> dict:
    """Feature + model config: prefer the saved ``feat_config``; else reconstruct
    from the checkpoint's ``args`` with the training-time defaults (fold models
    predate ``feat_config`` and used the defaults)."""
    a = ckpt.get("args", {}) or {}
    fc = ckpt.get("feat_config")
    if fc:
        cfg = dict(fc)
        # feat_config saves gr_scales as a list of floats; tolerate a raw string too.
        gs = cfg.get("gr_scales", [0.0])
        cfg["gr_scales"] = ([float(s) for s in gs] or [0.0]) if isinstance(gs, (list, tuple)) \
            else _parse_gr_scales(gs)
        cfg.setdefault("model", a.get("model") or "cnn")
        return cfg
    return {
        "model": a.get("model") or "cnn",
        "channels": a.get("channels", 64),
        "blocks": a.get("blocks", 6),
        "kernel": a.get("kernel", 3),
        "dropout": a.get("dropout", 0.1),
        "half_width": a.get("half_width", 40.0),
        "offset_step": a.get("offset_step", 1.0),
        "gr_scales": _parse_gr_scales(a.get("gr_scales", "0")),
        "attn_crop_ft": a.get("attn_crop_ft", 300.0),
        "attn_window_ft": a.get("attn_window_ft", 120.0),
        "attn_dim": a.get("attn_dim", 64),
        "attn_heads": a.get("attn_heads", 4),
        "attn_layers": a.get("attn_layers", 2),
        "attn_q_blocks": a.get("attn_q_blocks", 3),
    }


def build_model(cfg: dict, in_dim: int) -> torch.nn.Module:
    if cfg["model"] == "xattn":
        return XAttnResidualModel(
            in_dim, d_model=cfg["attn_dim"], n_heads=cfg["attn_heads"],
            n_layers=cfg["attn_layers"], window_ft=cfg["attn_window_ft"],
            q_blocks=cfg["attn_q_blocks"], kernel=cfg["kernel"], dropout=cfg["dropout"])
    return SeqResidualModel(in_dim, channels=cfg["channels"], n_blocks=cfg["blocks"],
                            kernel=cfg["kernel"], dropout=cfg["dropout"])


@torch.no_grad()
def predict_residual(model, wf, normalizer, cfg, device):
    F = normalizer.apply(wf.F)
    Ft = torch.from_numpy(np.ascontiguousarray(F)).unsqueeze(0).to(device)
    if cfg["model"] == "xattn":
        base_t = torch.from_numpy(wf.base.astype(np.float32)).unsqueeze(0).to(device)
        tok = torch.from_numpy(np.ascontiguousarray(wf.tw_tokens.astype(np.float32))).unsqueeze(0).to(device)
        twm = torch.ones(1, tok.shape[1], device=device)
        r = model(Ft, tok, twm, base_t).squeeze(0).cpu().numpy()
    else:
        r = model(Ft).squeeze(0).cpu().numpy()
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="trained checkpoint (.pt)")
    p.add_argument("--root", type=str, default=None, help="data root (default: ROGII_DATA_ROOT)")
    p.add_argument("--split", type=str, default="test", help="split to predict (default: test)")
    p.add_argument("--train-split", type=str, default="train",
                   help="split to refit the marker surface from IF the checkpoint has none")
    p.add_argument("--out", type=str, default="submission.csv")
    p.add_argument("--sample", type=str, default=None,
                   help="sample_submission.csv (default: {root}/sample_submission.csv)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--surface-max-points", type=int, default=3000,
                   help="marker-surface subsample cap when refitting (fold-model path)")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for the surface refit")
    p.add_argument("--range-pad-ft", type=float, default=0.0,
                   help="slack (ft) added to each well's typewell TVT range before the "
                        "in-range assertion (0 = strict; raise for a poorly-fit fold model)")
    p.add_argument("--no-range-check", action="store_true",
                   help="skip the per-well typewell-range assertion entirely")
    args = p.parse_args()

    root = os.path.expanduser(args.root) if args.root else data_root()
    sample_path = args.sample or os.path.join(root, "sample_submission.csv")
    device = torch.device(args.device)

    ckpt = torch.load(os.path.expanduser(args.ckpt), map_location="cpu", weights_only=False)
    in_dim = int(ckpt["in_dim"])
    cfg = resolve_config(ckpt)
    normalizer = Normalizer.from_dict(ckpt["normalizer"])
    print(f"[ckpt] {args.ckpt}: model={cfg['model']} in_dim={in_dim} "
          f"half_width={cfg['half_width']} gr_scales={cfg['gr_scales']}", flush=True)

    # Marker surface: pickled in all-data checkpoints; refit for fold models.
    surface = ckpt.get("surface")
    if surface is None:
        print(f"[surface] checkpoint has no surface -> refitting fit_marker_surface on "
              f"all '{args.train_split}' wells (format-check path)", flush=True)
        train_wells = load_dataset(root, args.train_split)
        surface = fit_marker_surface(train_wells, exclude_pad=None,
                                     max_points=args.surface_max_points,
                                     rng=np.random.default_rng(args.seed), n_restarts=0)
    else:
        print("[surface] using marker surface pickled in the checkpoint", flush=True)

    model = build_model(cfg, in_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    test_wells = load_dataset(root, args.split)
    print(f"[data] {len(test_wells)} '{args.split}' wells from {root}", flush=True)

    per_well = {}
    tw_ranges = {}
    for wid in sorted(test_wells.keys()):
        wd = test_wells[wid]
        ps = wd.ps_index  # real PS = last known TVT_input
        wf = build_features(wd, ps, surface,
                            half_width_ft=cfg["half_width"], offset_step_ft=cfg["offset_step"],
                            gr_scales=cfg["gr_scales"],
                            build_tw_tokens=(cfg["model"] == "xattn"),
                            attn_crop_ft=cfg["attn_crop_ft"])
        r = predict_residual(model, wf, normalizer, cfg, device)
        pred_tvt = reconstruct_tvt(wf.base, r)
        rows = eval_row_indices(wd.features["TVT_input"].to_numpy(float))
        per_well[wid] = (rows, pred_tvt[rows])
        tw = wd.typewell["TVT"].to_numpy(float)
        tw = tw[np.isfinite(tw)]
        tw_ranges[wid] = (float(tw.min()), float(tw.max()))

    df = build_submission_frame(per_well)
    sample_df = pd.read_csv(sample_path)

    summary = validate_submission(
        df, sample_df,
        tw_ranges=(None if args.no_range_check else tw_ranges),
        range_pad_ft=args.range_pad_ft)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)

    print("\n===== SUBMISSION SUMMARY =====", flush=True)
    print(f"wrote {args.out}: {summary['n_rows']} rows across {summary['n_wells']} wells", flush=True)
    print(f"id-set match vs sample_submission: {'PASS' if summary['id_set_match'] else 'FAIL'} "
          f"({len(sample_df)} sample ids)", flush=True)
    print(f"global TVT range: [{summary['tvt_min']:.2f}, {summary['tvt_max']:.2f}]  (no NaN/inf)", flush=True)
    for wid in sorted(summary["per_well"]):
        pw = summary["per_well"][wid]
        lo, hi = tw_ranges[wid]
        print(f"  {wid}: n={pw['n']:6d}  TVT[{pw['min']:.2f}, {pw['max']:.2f}]  "
              f"typewell[{lo:.2f}, {hi:.2f}]", flush=True)
    print("VALIDATION: PASS", flush=True)


if __name__ == "__main__":
    main()
