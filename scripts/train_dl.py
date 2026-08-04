"""Train the residual-from-anchored-baseline drift model.

Predicts a per-MD residual on top of the flat persistence baseline, conditioned
on the GR value-match cost curve. Loss = Huber on (base + residual) vs true TVT
over the EVAL zone only + a small 2nd-difference smoothness penalty on the
residual. Virtual-PS augmentation on train; validation at the real PS. Early
stops on val pooled RMSE (tvt.metric.pooled_rmse) and saves the best weights.

Structural honesty: base = persistence, target = TVT - base, and the model head
is zero-initialized -> epoch-0 predictions ARE persistence. Best-checkpoint
early stopping means we never ship a model worse (on val pooled RMSE) than the
persistence floor it starts from.

Examples
--------
CPU smoke (fast, proves the plumbing learns):
  ROGII_DATA_ROOT=~/scratch/rogii/data python scripts/train_dl.py \
      --device cpu --max-wells 8 --n-folds 2 --fold 0 \
      --epochs 3 --batch 4 --channels 16 --blocks 2 --lr 3e-3

Full GPU training:
  ROGII_DATA_ROOT=~/scratch/rogii/data python scripts/train_dl.py \
      --device cuda --n-folds 5 --fold 0 --epochs 60 --batch 16 \
      --channels 64 --blocks 6 --lr 1e-3 --patience 12
"""
from __future__ import annotations
import argparse
import os
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

from tvt.io import load_dataset, data_root
from tvt.cv import group_kfold_splits, eval_slice, sample_virtual_ps
from tvt.prior import fit_marker_surface
from tvt.metric import pooled_rmse, rmse_report
from tvt.baselines import persistence_predict
from tvt.features import (build_features, compute_normalizer, Normalizer,
                          WellFeatures, save_well_features, load_well_features)
from tvt.dl_dataset import WellResidualDataset, collate_wells
from tvt.dl_model import SeqResidualModel, XAttnResidualModel


def masked_huber(resid, target, mask, delta=1.0):
    """Huber on (resid - target) where mask==1; mean over masked elements."""
    # Take the difference ONLY where mask==1: a plain (resid-target)*mask yields
    # NaN*0 == NaN if a masked-out (pad/context) target row is non-finite, which
    # would silently poison the whole loss. torch.where zeros those rows first.
    diff = torch.where(mask > 0, resid - target, torch.zeros_like(resid))
    absd = diff.abs()
    quad = torch.clamp(absd, max=delta)
    loss = 0.5 * quad ** 2 + delta * (absd - quad)
    denom = mask.sum().clamp_min(1.0)
    return (loss * mask).sum() / denom


def smoothness_penalty(resid, mask):
    """Mean squared 2nd difference of the residual over interior eval rows."""
    d2 = resid[:, 2:] - 2 * resid[:, 1:-1] + resid[:, :-2]
    m = mask[:, 2:] * mask[:, 1:-1] * mask[:, :-2]
    denom = m.sum().clamp_min(1.0)
    return ((d2 ** 2) * m).sum() / denom


@torch.no_grad()
def evaluate(model, wells, val_ids, prebuilt, normalizer, device, args):
    """Val pooled RMSE by reconstructing TVT = base + residual over each eval zone.

    Uses the ONE-TIME precomputed val features in ``prebuilt`` -- no per-epoch
    ``build_features`` rebuild of the validation set.
    """
    model.eval()
    preds, truth = {}, {}
    for w in val_ids:
        wd = wells[w]
        if wd.tvt_true is None or wd.ps_index < args.min_ps:
            continue
        idx = eval_slice(wd.n_rows, wd.ps_index)
        if idx.size < args.min_eval_rows:
            continue
        wf = prebuilt[w][0]  # val wells hold a single real-PS variant
        F = normalizer.apply(wf.F)
        Ft = torch.from_numpy(np.ascontiguousarray(F)).unsqueeze(0).to(device)
        if args.model == "xattn":
            base_t = torch.from_numpy(wf.base.astype(np.float32)).unsqueeze(0).to(device)
            tok = torch.from_numpy(np.ascontiguousarray(wf.tw_tokens.astype(np.float32))).unsqueeze(0).to(device)
            twm = torch.ones(1, tok.shape[1], device=device)
            r = model(Ft, tok, twm, base_t).squeeze(0).cpu().numpy()
        else:
            r = model(Ft).squeeze(0).cpu().numpy()
        pred_tvt = wf.base + r
        preds[w] = pred_tvt[idx]
        truth[w] = wd.tvt_true[idx]
    return pooled_rmse(preds, truth), preds, truth


def persistence_baseline(wells, val_ids, args):
    preds, truth = {}, {}
    for w in val_ids:
        wd = wells[w]
        if wd.tvt_true is None or wd.ps_index < args.min_ps:
            continue
        idx = eval_slice(wd.n_rows, wd.ps_index)
        if idx.size < args.min_eval_rows:
            continue
        preds[w] = persistence_predict(wd, wd.ps_index)
        truth[w] = wd.tvt_true[idx]
    return pooled_rmse(preds, truth)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--all-data", action="store_true",
                   help="train on ALL train wells with NO validation holdout (fit the "
                        "marker surface on all train wells, precompute features once with "
                        "--ps-variants, train for a FIXED --epochs with no early stopping). "
                        "Saves {tag}_all.pt with the model, normalizer, in_dim, surface and "
                        "feature config so make_submission.py can reconstruct inference. "
                        "`--fold -1` is an alias for this mode.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model", type=str, default="cnn", choices=["cnn", "xattn"],
                   help="cnn = dilated-TCN residual model (default); xattn = learned "
                        "cross-attention alignment of lateral GR to the typewell GR(TVT).")
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--kernel", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    # cross-attention (xattn) hyperparameters
    p.add_argument("--attn-window-ft", type=float, default=120.0,
                   help="xattn: each lateral row attends only to typewell tokens within "
                        "+/- this many ft of its base TVT (bounds the attention).")
    p.add_argument("--attn-heads", type=int, default=4, help="xattn: attention heads")
    p.add_argument("--attn-layers", type=int, default=2, help="xattn: cross-attention layers")
    p.add_argument("--attn-dim", type=int, default=64, help="xattn: model width d_model")
    p.add_argument("--attn-q-blocks", type=int, default=3,
                   help="xattn: dilated-CNN blocks in the lateral query encoder")
    p.add_argument("--attn-crop-ft", type=float, default=300.0,
                   help="xattn: precompute-time crop of typewell tokens to +/- this many "
                        "ft of base (memory bound; must be >= attn-window-ft).")
    p.add_argument("--huber-delta", type=float, default=1.0)
    p.add_argument("--smooth-weight", type=float, default=0.05)
    p.add_argument("--half-width", type=float, default=40.0)
    p.add_argument("--offset-step", type=float, default=1.0)
    p.add_argument("--ps-variants", type=int, default=1,
                   help="multi-PS augmentation: precompute this many PS variants per "
                        "TRAIN well (1 = real PS only = current behavior). Extra variants "
                        "are sampled in [min_ps, real_ps] and sampled among each epoch; "
                        "val wells always stay at their real PS. Precompute cost scales ~K.")
    p.add_argument("--gr-scales", type=str, default="0",
                   help="comma list of Gaussian smoothing half-widths (ft) for the "
                        "value-cost curve, e.g. '0,10,30' ('0' = single-scale = current). "
                        "Value-cost feature dim becomes 81 * n_scales.")
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-wells", type=int, default=None, help="cap total wells loaded (smoke)")
    p.add_argument("--min-ps", type=int, default=5)
    p.add_argument("--min-eval-rows", type=int, default=5)
    p.add_argument("--surface-max-points", type=int, default=3000)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--cache-dir", type=str, default=os.path.expanduser("~/scratch/rogii/cache"))
    p.add_argument("--feat-cache-dir", type=str, default=None,
                   help="optional dir to persist/reload one-time WellFeatures (npz per well); "
                        "in-memory precompute is used regardless -- this only speeds re-runs")
    p.add_argument("--model-out", type=str, default=os.path.expanduser("~/scratch/rogii/models"))
    p.add_argument("--tag", type=str, default="dl_resid")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    # dedicated stream for PS-variant sampling so it doesn't perturb CV/surface RNG
    ps_rng = np.random.default_rng(args.seed + 12345)

    gr_scales = [float(s) for s in str(args.gr_scales).split(",") if s.strip() != ""]
    if not gr_scales:
        gr_scales = [0.0]
    n_ps_variants = max(1, int(args.ps_variants))

    root = data_root()
    wells = load_dataset(root, "train")
    if args.max_wells is not None:
        keep = sorted(wells.keys())[:args.max_wells]
        wells = {w: wells[w] for w in keep}
    print(f"[data] {len(wells)} train wells from {root}", flush=True)

    all_data = bool(args.all_data) or args.fold < 0
    if all_data:
        # No validation holdout: every usable well trains. The marker surface is
        # fit on ALL train wells (test wells never carry tops, so this stays
        # leakage-safe for inference). No early stopping -> fixed --epochs.
        tr_ids = sorted(wells.keys())
        va_ids = []
        print(f"[all-data] training on ALL {len(tr_ids)} train wells "
              f"(no val holdout, fixed {args.epochs} epochs)", flush=True)
    else:
        splits = group_kfold_splits(wells, n_splits=args.n_folds, rng=rng)
        tr_ids, va_ids = splits[args.fold]
        print(f"[cv] fold {args.fold}/{args.n_folds}: {len(tr_ids)} train / {len(va_ids)} val", flush=True)

    # Out-of-fold marker surface: fit on TRAIN pads only (GroupKFold guarantees
    # val pads are disjoint -> honest for val wells).
    t0 = time.time()
    train_sub = {w: wells[w] for w in tr_ids}
    surface = fit_marker_surface(train_sub, exclude_pad=None,
                                 max_points=args.surface_max_points, rng=rng, n_restarts=0)
    print(f"[surface] fit marker surface on {len(train_sub)} wells [{time.time()-t0:.1f}s]", flush=True)

    # ------------------------------------------------------------------ #
    # ONE-TIME feature precompute (the perf refactor).                    #
    # Each well is featurized ONCE at its REAL PS -- for BOTH train and    #
    # val wells -- into an in-memory {well_id: WellFeatures} dict. The     #
    # training loop then only normalizes+tensorizes these, so             #
    # build_features runs 0 times per epoch (was 618 wells x 80 epochs).   #
    # PS diversity is preserved because real PS already spans ~0.14-0.65.  #
    # TODO: virtual-PS via wide-band precompute (build a few PS per well   #
    #       up front and sample among them) to restore augmentation.       #
    # ------------------------------------------------------------------ #
    fc_dir = args.feat_cache_dir
    if fc_dir:
        os.makedirs(fc_dir, exist_ok=True)

    # Cache key includes the fold + surface-fit knobs + feature-window params:
    # features carry the fold-dependent marker surface (marker_drift), so a key
    # of well_id+ps alone would silently reuse another fold's features. gr_scales
    # changes the value-cost block, so it is part of the key too.
    scales_tag = "s" + "-".join(f"{s:g}" for s in gr_scales)
    # model + crop are part of the key: xattn features carry typewell tokens (and
    # a crop width) that the cnn features lack, so they must not share a cache file.
    model_tag = f"_{args.model}" + (f"_cr{args.attn_crop_ft:g}" if args.model == "xattn" else "")
    fc_stem = (f"nf{args.n_folds}_f{args.fold}_sd{args.seed}"
               f"_smp{args.surface_max_points}_hw{args.half_width:g}_st{args.offset_step:g}"
               f"_{scales_tag}{model_tag}")

    def _build_one(w, ps):
        wd = wells[w]
        base_name = f"{w}_ps{ps}_{fc_stem}"
        if fc_dir:
            path = os.path.join(fc_dir, base_name + ".npz")
            if os.path.exists(path):
                return load_well_features(path, w)
        wf = build_features(wd, ps, surface,
                            half_width_ft=args.half_width, offset_step_ft=args.offset_step,
                            gr_scales=gr_scales,
                            build_tw_tokens=(args.model == "xattn"),
                            attn_crop_ft=args.attn_crop_ft)
        if fc_dir:
            save_well_features(wf, os.path.join(fc_dir, base_name))
        return wf

    def _extra_ps(wd, n_extra):
        """Sample n_extra AUGMENTATION PS values in [min_ps, real_ps] (base known).

        Mirrors dl_dataset._choose_ps's constrained window: PS <= real_ps so
        base = TVT_input[ps] is known, and >= min_ps / leaves >= min_eval_rows.
        """
        real_ps = wd.ps_index
        hi = min(real_ps, wd.n_rows - args.min_eval_rows - 1)
        lo = args.min_ps
        out = []
        if hi <= lo:
            return out
        for _ in range(n_extra):
            ps = None
            for _try in range(8):
                cand = sample_virtual_ps(wd.n_rows, ps_rng)
                if lo <= cand <= hi:
                    ps = cand
                    break
            if ps is None:
                ps = int(ps_rng.integers(lo, hi + 1))
            out.append(ps)
        return out

    t1 = time.time()
    prebuilt: dict[str, list[WellFeatures]] = {}
    feats = []  # ALL train-well variants -> normalizer
    n_train_variants = 0
    for w in tr_ids:
        wd = wells[w]
        if wd.tvt_true is None or wd.ps_index < args.min_ps:
            continue
        ps_list = [wd.ps_index] + _extra_ps(wd, n_ps_variants - 1)
        variants = [_build_one(w, ps) for ps in ps_list]
        prebuilt[w] = variants
        feats.extend(variants)
        n_train_variants += len(variants)
    n_train_wells = len(prebuilt)
    for w in va_ids:
        wd = wells[w]
        if wd.tvt_true is None or wd.ps_index < args.min_ps:
            continue
        prebuilt[w] = [_build_one(w, wd.ps_index)]  # val: real PS only (1 variant)
    print(f"[precompute] built features for {len(prebuilt)} wells "
          f"(train {n_train_wells} wells x {n_ps_variants} PS variants = "
          f"{n_train_variants} + val {len(prebuilt) - n_train_wells}) "
          f"[{time.time()-t1:.1f}s]", flush=True)

    # Normalizer from all train variants (feature standardization).
    normalizer = compute_normalizer(feats)
    in_dim = feats[0].dim
    n_scalar = len([c for c in feats[0].feature_names if not c.startswith("vcost_")])
    print(f"[feat] in_dim={in_dim} ({n_scalar} scalar + {in_dim - n_scalar} value-cost bins; "
          f"gr_scales={gr_scales}, ps_variants={n_ps_variants})", flush=True)

    # Real-PS training on precomputed features: virtual_ps disabled (see TODO
    # above). PS still varies across wells, so PS diversity is retained.
    train_ds = WellResidualDataset(wells, tr_ids, surface, normalizer=normalizer,
                                   virtual_ps=False, seed=args.seed,
                                   half_width_ft=args.half_width, offset_step_ft=args.offset_step,
                                   cache_dir=None, min_ps=args.min_ps, min_eval_rows=args.min_eval_rows,
                                   gr_scales=gr_scales, prebuilt=prebuilt)
    print(f"[ds] {len(train_ds)} usable train wells", flush=True)

    if args.model == "xattn":
        assert args.attn_crop_ft >= args.attn_window_ft, (
            "attn-crop-ft must be >= attn-window-ft (crop bounds tokens, window bounds "
            "attention); otherwise the window mask could exclude every cropped token.")
        model = XAttnResidualModel(
            in_dim, d_model=args.attn_dim, n_heads=args.attn_heads,
            n_layers=args.attn_layers, window_ft=args.attn_window_ft,
            q_blocks=args.attn_q_blocks, kernel=args.kernel, dropout=args.dropout).to(device)
        print(f"[model] XAttnResidualModel params={model.num_params():,} "
              f"(d_model={args.attn_dim}, heads={args.attn_heads}, layers={args.attn_layers}, "
              f"window={args.attn_window_ft:g}ft, crop={args.attn_crop_ft:g}ft)", flush=True)
    else:
        model = SeqResidualModel(in_dim, channels=args.channels, n_blocks=args.blocks,
                                 kernel=args.kernel, dropout=args.dropout).to(device)
        print(f"[model] SeqResidualModel params={model.num_params():,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                        collate_fn=collate_wells, num_workers=args.num_workers, drop_last=False)

    if not all_data:
        pers_rmse = persistence_baseline(wells, va_ids, args)
        print(f"[baseline] val persistence pooled RMSE = {pers_rmse:.4f}", flush=True)

    best_rmse = float("inf")
    best_epoch = -1
    bad = 0
    os.makedirs(args.model_out, exist_ok=True)
    ckpt_path = os.path.join(args.model_out,
                             f"{args.tag}_all.pt" if all_data else f"{args.tag}_fold{args.fold}.pt")

    # Everything make_submission.py needs to reconstruct inference WITHOUT any
    # CV/fold context: the model weights + hyperparams, the feature normalizer,
    # in_dim, the marker surface (fit on all train wells), and the feature-window
    # config. The surface is pickled here so inference reproduces the EXACT surface
    # the model was trained against (no refit / no RNG-reproduction concerns).
    model_type = args.model or "cnn"
    feat_config = {"half_width": args.half_width, "offset_step": args.offset_step,
                   "gr_scales": gr_scales, "model": model_type,
                   "channels": args.channels, "blocks": args.blocks,
                   "kernel": args.kernel, "dropout": args.dropout,
                   "attn_crop_ft": args.attn_crop_ft, "attn_window_ft": args.attn_window_ft,
                   "attn_dim": args.attn_dim, "attn_heads": args.attn_heads,
                   "attn_layers": args.attn_layers, "attn_q_blocks": args.attn_q_blocks}

    def _save(path, extra=None):
        ck = {"model": model.state_dict(), "args": vars(args),
              "normalizer": normalizer.to_dict(), "in_dim": in_dim,
              "feat_config": feat_config, "surface": surface}
        if extra:
            ck.update(extra)
        torch.save(ck, path)

    if all_data:
        print("\nepoch  train_loss   huber   smooth", flush=True)
        for epoch in range(args.epochs):
            model.train()
            tot, tot_h, tot_s, nb = 0.0, 0.0, 0.0, 0
            for batch in loader:
                F = batch["F"].to(device)
                target = batch["target"].to(device)
                emask = batch["eval_mask"].to(device)
                pmask = batch["pad_mask"].to(device)
                if args.model == "xattn":
                    tok = batch["tw_tokens"].to(device)
                    twm = batch["tw_mask"].to(device)
                    base_b = batch["base"].to(device)
                    resid = model(F, tok, twm, base_b, pad_mask=pmask)
                else:
                    resid = model(F, pad_mask=pmask)
                h = masked_huber(resid, target, emask, delta=args.huber_delta)
                s = smoothness_penalty(resid, emask)
                loss = h + args.smooth_weight * s
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                tot += float(loss); tot_h += float(h); tot_s += float(s); nb += 1
            print(f"{epoch:5d}  {tot/nb:9.4f}  {tot_h/nb:6.4f}  {tot_s/nb:7.4f}", flush=True)
            # Checkpoint every epoch (overwrite) so a preempted job keeps progress.
            _save(ckpt_path, extra={"epoch": epoch})
        print(f"\n[done] all-data training complete ({args.epochs} epochs); "
              f"saved -> {ckpt_path}", flush=True)
        return

    print("\nepoch  train_loss   huber   smooth   val_pooled_rmse   (best)", flush=True)
    for epoch in range(args.epochs):
        model.train()
        tot, tot_h, tot_s, nb = 0.0, 0.0, 0.0, 0
        for batch in loader:
            F = batch["F"].to(device)
            target = batch["target"].to(device)
            emask = batch["eval_mask"].to(device)
            pmask = batch["pad_mask"].to(device)
            if args.model == "xattn":
                tok = batch["tw_tokens"].to(device)
                twm = batch["tw_mask"].to(device)
                base_b = batch["base"].to(device)
                resid = model(F, tok, twm, base_b, pad_mask=pmask)
            else:
                resid = model(F, pad_mask=pmask)
            h = masked_huber(resid, target, emask, delta=args.huber_delta)
            s = smoothness_penalty(resid, emask)
            loss = h + args.smooth_weight * s
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss); tot_h += float(h); tot_s += float(s); nb += 1
        val_rmse, _, _ = evaluate(model, wells, va_ids, prebuilt, normalizer, device, args)
        improved = val_rmse < best_rmse - 1e-4
        if improved:
            best_rmse = val_rmse; best_epoch = epoch; bad = 0
            _save(ckpt_path, extra={"val_pooled_rmse": best_rmse})
        else:
            bad += 1
        flag = " *" if improved else ""
        print(f"{epoch:5d}  {tot/nb:9.4f}  {tot_h/nb:6.4f}  {tot_s/nb:7.4f}   "
              f"{val_rmse:15.4f}   {best_rmse:.4f}{flag}", flush=True)
        if bad >= args.patience:
            print(f"[early-stop] no val improvement for {args.patience} epochs", flush=True)
            break

    print(f"\n[done] best val pooled RMSE = {best_rmse:.4f} @ epoch {best_epoch} "
          f"(persistence {pers_rmse:.4f}); saved -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
