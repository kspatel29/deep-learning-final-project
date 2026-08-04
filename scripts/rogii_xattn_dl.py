#!/usr/bin/env python
"""STAGE B -- LEARNED COST VOLUME C(MD, TVT) as a drop-in HMM emission.

Trained by BLOCK-LEVEL cross-entropy over TVT bins (S1: no decoder in the loop),
then FROZEN and decoded by the exact grid-HMM (scripts/rogii_xattn.py, which is a
frozen copy of scripts/rogii_gridhmm.py).

=== THE ARCHITECTURE IS DICTATED BY MEASUREMENT, NOT BY ANALOGY ============
Three measured facts (773 train wells; scripts/probe_scale_xattn.py,
probe2_xattn.py, probe3_xattn.py) fix the design:

 (M1) THE TWO SIDES LIVE AT WILDLY DIFFERENT SCALES.  Lateral GR decorrelates in
      37 ft of MD.  |dTVT/dMD| median 0.010 => 100 ft of lateral MD is ~1 ft of
      typewell TVT (2 typewell samples).  Over the WHOLE suffix (med 4840 ft MD)
      the well traverses only ~26 ft of TVT -- less than ONE typewell GR
      correlation length (35 ft).
      => A SYMMETRIC two-window "wiggle-trace matcher" (the RAFT/GC-Net analogy)
      is WRONG here: there is no shared wiggle signature to correlate.  The
      lateral's fast wiggle is NOT stratigraphic -- the typewell is essentially
      CONSTANT across it.
      => THE ENCODERS ARE ASYMMETRIC BY CONSTRUCTION:
           lateral  encoder: WIDE receptive field (~500 ft MD) -- its job is
                             LEARNED SMOOTHING (measured: a 51 ft box raises the
                             oracle R^2 0.396 -> 0.597; the net learns the filter
                             bank instead of us hand-picking one box).
           typewell encoder: NARROW receptive field (~13 samples = 6.5 ft TVT) --
                             because that is all the TVT a lateral window spans.
      This asymmetry IS the finding.  A symmetric design would burn capacity
      correlating noise.

 (M2) THE HAND-MADE EMISSION IS A SPECIAL CASE OF THIS ONE.  Score is a weighted
      L2 in feature space:
          C[i,t] = -0.5 * exp(-2*logsig_i) * sum_k w_k (a_ik - b_tk)^2
      At d=1, a=lateral GR, b=typewell GR, w=1, exp(-2logsig)=1/gs^2 this is
      EXACTLY the incumbent's -0.5*((GR - GR_tw(t))/gs)^2.  So the learned model
      strictly generalises the hand-made one, and any gain is attributable.

 (M3) THE EMISSION IS NOT INFORMATION-LIMITED -- IT IS CALIBRATION-LIMITED.
      Oracle: |dGR/dTVT| med 8.32 GR/ft, residual sd 8.52 => ONE station carries
      TVT sd ~1.04 ft; N_eff = N/tau_eff ~ 30 independent looks per well.  The
      GR channel can support ~1 ft RMSE.  ctrl GOOD is 6.0950.  So the ceiling is
      far away and the loss is NOT missing information.
      Two calibration defects were measured instead: `gs` inflated 3.68x by a
      fillna(0) bug, and a per-station product that treats a residual with
      integrated autocorrelation tau_eff~104-157 as INDEPENDENT (overcount).
      => the net predicts a PER-STATION logsig (heteroscedastic reliability -- the
      hand model has ONE gs per well, and 16.7% of wells have oracle R^2<=0), and
      the decode temperature `tau` is SWEPT -- FOR BOTH the learned AND the
      hand-made emission (scripts/rogii_xattn.py).  Comparing a CE-calibrated
      learned emission against an UNCALIBRATED hand emission would be rigged:
      cross-entropy calibrates sharpness for free, so the learned model would
      "win" for reasons that have nothing to do with representation.

=== NORMALISATION (justified, not guessed) =================================
Per-well ROBUST standardisation (median / 1.4826*MAD) of BOTH the lateral GR and
the typewell GR, each by its OWN statistics.  Legal: GR is given at every station
including the suffix, and the typewell is given -- no label is touched.
Why not absolute GR: the measured oracle affine GAIN between lateral and typewell
has median 0.759 (p10 0.42, p90 1.06), i.e. the identity map the incumbent
assumes is simply wrong, and it varies per well.  Why not window-demeaning
(pure "shape"): per (M1) there is no shape at window scale -- demeaning would
delete the ONLY signal, which is the LEVEL.  Robust per-well standardisation
removes the per-well gain/offset while keeping the level.
A rigid GR datum-shift previously scored 13.79 (worse) -- consistent: a global
shift with no per-well scale is the wrong invariance.

=== PRIOR LEAKAGE (why C cannot smuggle in a TVT prior) ====================
CE over TVT bins learns p(t | y) under the TRAINING marginal p(t), i.e.
log p(y|t) + log p(t).  An HMM emission must be the LIKELIHOOD p(y|t); a smuggled
log p(t) would be multiplied ~120 times per well and act as a huge bogus
"stay in the pay zone" prior.  Blocked BY CONSTRUCTION: both encoders are
translation-equivariant convs with NO positional encoding, and the score is an
L2 between LOCAL features -- so C[i,t] is a function of the two window SHAPES
only and cannot depend on the absolute value of t.  --logit_adjust additionally
subtracts an empirical log p(t) during training to mop up any residual
level-mediated prior; it is an ABLATION, reported.

=== INTEGRITY =============================================================
 * Eval wells (the 28-well tail-enriched smoke + a random subset) are EXCLUDED
   from training by well id.  Verified: the train split has ZERO train<->train
   duplicate wells and the 3 visible test wells reuse their train ids
   (scripts/probe_dup_xattn.py), so an id-level split is sufficient.
 * The target well's own TVT / markers are NEVER an input -- the net sees only
   its GR, its typewell, and its OWN visible heel (TVT_input), all given at test.
 * Multi-PS augmentation resamples the PS per example, so the heel context the
   net conditions on matches deployment.
 * No tuning on the eval wells: the tau sweep is reported in full.
"""
from __future__ import annotations
import os, sys, time, argparse, json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from tvt.io import load_dataset, data_root

TAIL_WELLS = ['5f4d2a52', '81bf5923', '4caa7289', 'ab112491', 'bb682ebd',
              '11d0f5ac', '8612b37f', 'd924e971', '05a0ee4d']


# ===========================================================================
# data
# ===========================================================================
def robust_norm(x):
    """(x - median)/(1.4826*MAD), clipped.  Per-well, uses GR only => LEGAL."""
    x = np.asarray(x, float)
    m = np.nanmedian(x)
    s = 1.4826 * np.nanmedian(np.abs(x - m))
    if not np.isfinite(s) or s < 1e-6:
        s = np.nanstd(x)
    if not np.isfinite(s) or s < 1e-6:
        s = 1.0
    return np.clip((x - m) / s, -5.0, 5.0), float(m), float(s)


class Well:
    """Per-well tensors.  Nothing here touches the label except `tvt` (training
    target only) -- and `tvt` is never fed to the network."""
    __slots__ = ('wid', 'gr', 'grn', 'z', 'md', 'tvt', 'tvt_in', 'grid', 'twn',
                 'tw_tvt', 'tw_gr', 'n', 'kn', 'ev')

    def __init__(self, d, grid_dt=0.5):
        hw = d.features
        self.wid = d.well_id
        self.gr = hw['GR'].interpolate(limit_direction='both').to_numpy(float)
        self.z = hw['Z'].to_numpy(float)
        self.md = hw['MD'].to_numpy(float)
        self.tvt_in = hw['TVT_input'].to_numpy(float)
        self.tvt = np.asarray(d.tvt_true, float) if d.tvt_true is not None else None
        self.n = len(self.gr)
        self.kn = np.flatnonzero(np.isfinite(self.tvt_in))
        self.ev = np.flatnonzero(~np.isfinite(self.tvt_in))
        if not np.isfinite(self.gr).all():
            self.gr = np.nan_to_num(self.gr, nan=float(np.nanmean(self.gr)))
        self.grn = robust_norm(self.gr)[0]
        tw = d.typewell.sort_values('TVT')
        self.tw_tvt = tw['TVT'].to_numpy(float)
        self.tw_gr = tw['GR'].fillna(tw['GR'].mean()).to_numpy(float)
        g0, g1 = float(self.tw_tvt[0]), float(self.tw_tvt[-1])
        self.grid = np.arange(g0, g1 + grid_dt, grid_dt)
        self.twn = robust_norm(np.interp(self.grid, self.tw_tvt, self.tw_gr))[0]

    def context(self, ps):
        """Per-well adaptation vector from the visible heel ONLY (indices <= ps).
        This is the learned analogue of the hand model's (gs, gain, off): it lets
        the net calibrate the lateral<->typewell relation per well, which the
        measurements say varies a lot (oracle gain p10 0.42 -> p90 1.06)."""
        kn = self.kn[self.kn <= ps]
        if len(kn) < 5:
            return np.zeros(6, np.float32)
        t = self.tvt_in[kn]
        tw_at = np.interp(t, self.tw_tvt, self.tw_gr)
        a = self.gr[kn]
        r = a - tw_at
        sd = float(np.std(r))
        try:
            A = np.column_stack([tw_at, np.ones(len(kn))])
            cf = np.linalg.lstsq(A, a, rcond=None)[0]
            gain, off = float(cf[0]), float(cf[1])
            if not np.isfinite(gain) or not (0.05 < gain < 5.0):
                gain, off = 1.0, 0.0
        except Exception:
            gain, off = 1.0, 0.0
        v = float(np.var(a))
        r2 = 1.0 - float(np.var(r)) / max(v, 1e-9)
        # dip over the last 30 heel stations (the incumbent's `ir`)
        tl = kn[-30:]
        if len(tl) >= 4:
            dm = np.diff(self.md[tl]); m = dm > 0
            ir = float(np.median((np.diff(self.tvt_in[tl]) + np.diff(self.z[tl]))[m] / dm[m])) \
                if m.sum() >= 3 else 0.0
        else:
            ir = 0.0
        return np.array([sd / 20.0, gain, off / 20.0, r2, ir * 20.0,
                         np.log10(max(len(kn), 1)) - 3.0], np.float32)


# ===========================================================================
# model
# ===========================================================================
def build_model(torch, nn, d=32, ctx=6, lat_ch=48, ty_ch=48, log_temp0=0.0):
    class LateralEnc(nn.Module):
        """WIDE receptive field: k=5 with dilations 1,2,4,8,16,32 =>
        RF = 1 + 4*(1+2+4+8+16+32) = 253 ft of MD.  Its job is LEARNED SMOOTHING
        (measured optimum for a hand box: ~51 ft; the net picks its own bank)."""
        def __init__(self):
            super().__init__()
            chs = [1 + ctx] + [lat_ch] * 6
            self.convs = nn.ModuleList([
                nn.Conv1d(chs[i], chs[i + 1], 5, padding=2 * (2 ** i), dilation=2 ** i)
                for i in range(6)])
            self.norms = nn.ModuleList([nn.GroupNorm(4, lat_ch) for _ in range(6)])
            self.head = nn.Conv1d(lat_ch, d + 1, 1)      # d features + 1 logsig

        def forward(self, x):                            # x: (B, 1+ctx, T)
            h = x
            for i, (c, n) in enumerate(zip(self.convs, self.norms)):
                y = torch.relu(n(c(h)))
                h = y if i == 0 else h[:, :lat_ch] + y   # residual after the stem
            o = self.head(h)
            return o[:, :d], o[:, d]                     # (B,d,T), (B,T)

    class TypeEnc(nn.Module):
        """NARROW receptive field: k=5, dilations 1,2 => RF = 13 samples = 6.5 ft
        TVT.  Deliberate: 100 ft of lateral MD spans only ~1 ft of TVT, so a wide
        typewell window would model a span the lateral never sees."""
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv1d(1, ty_ch, 5, padding=2)
            self.c2 = nn.Conv1d(ty_ch, ty_ch, 5, padding=2, dilation=1)
            self.c3 = nn.Conv1d(ty_ch, ty_ch, 5, padding=4, dilation=2)
            self.n1 = nn.GroupNorm(4, ty_ch); self.n2 = nn.GroupNorm(4, ty_ch)
            self.head = nn.Conv1d(ty_ch, d, 1)

        def forward(self, x):                            # x: (B,1,G)
            h = torch.relu(self.c1(x))
            h = torch.relu(self.n1(self.c2(h))) + h
            h = torch.relu(self.n2(self.c3(h))) + h
            return self.head(h)                          # (B,d,G)

    class CostVolume(nn.Module):
        """C[i,t] = -0.5*exp(-2*logsig_i) * sum_k w_k (ah_ik - bh_tk)^2

        where ah, bh are the encoder features L2-NORMALISED to the unit sphere.
        It is still a Gaussian emission -- just in a LEARNED, NORMALISED feature
        space rather than in raw GR: at d=1 with the identity feature it is the
        incumbent's -0.5*((GR - GR_tw(t))/gs)^2 up to the normalisation.

        WHY NORMALISE (this was diagnosed, not assumed): with UNNORMALISED
        features ||a-b||^2 is unbounded, so the L=40-station block sum starts
        astronomically peaked -- training CE began at ~15 nats, ABOVE the
        ln(G)~7.5 of a UNIFORM prediction, i.e. confidently WRONG -- and the one
        temperature scalar that has to undo it barely moved in 2900 steps
        (log_temp 3.689 -> 3.710).  Normalising bounds ||ah-bh||^2 in [0,4] and
        hands sharpness control to `logsig` + `log_temp`, which is the standard
        contrastive-learning parametrisation and is well conditioned.
        Computed by matmul: ||a-b||^2_w = (a^2)@w - 2 (a*w)@b^T + (b^2)@w.
        """
        def __init__(self, log_temp0=0.0):
            super().__init__()
            self.lat = LateralEnc(); self.ty = TypeEnc()
            self.logw = nn.Parameter(torch.zeros(d))
            # log_temp is INITIALISED at ln(L) so the BLOCK emission starts as the
            # per-station AVERAGE log-lik, not the SUM.  Rationale is measured, not
            # cosmetic: the GR residual has integrated autocorrelation tau_eff
            # ~104-157, so a raw sum over L=40 stations is wildly overconfident.
            # Starting at the sum makes the block softmax so peaked that CE begins
            # ABOVE the uniform-distribution value (~ln G) and the single scalar
            # that has to undo it learns far too slowly.
            self.log_temp = nn.Parameter(torch.tensor(float(log_temp0)))

        def forward(self, lat_x, ty_x):
            a, logsig = self.lat(lat_x)                  # (B,d,T), (B,T)
            b = self.ty(ty_x)                            # (B,d,G)
            a = a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)
            b = b / b.norm(dim=1, keepdim=True).clamp_min(1e-6)
            w = torch.nn.functional.softplus(self.logw) + 1e-3      # (d,)
            aw = a * w[None, :, None]
            a2 = (a * aw).sum(1)                         # (B,T)
            b2 = (b * b * w[None, :, None]).sum(1)       # (B,G)
            ab = torch.einsum('bdt,bdg->btg', aw, b)     # (B,T,G)
            d2 = a2[:, :, None] - 2 * ab + b2[:, None, :]
            prec = torch.exp(-2 * logsig)                # (B,T)
            C = -0.5 * d2 * prec[:, :, None] * torch.exp(-self.log_temp)
            return C, logsig

    return CostVolume(log_temp0)


# ===========================================================================
# training
# ===========================================================================
def lat_input(np_, w, ps, T0, T1):
    """(1+ctx, T) input: normalized GR + the heel context broadcast along MD."""
    c = w.context(ps)
    g = w.grn[T0:T1][None, :]
    return np.concatenate([g, np.repeat(c[:, None], T1 - T0, axis=1)], 0).astype(np.float32)


def export_logC(torch, np, model, ds, wids, dev, args, t0):
    """Export the frozen learned emission for the EVAL wells, on their SUFFIX
    stations, over each well's own TVT grid.  scripts/rogii_xattn.py --dl_npz
    then decodes it with the exact grid-HMM -- the SAME harness, the SAME gates,
    the SAME wells as the hand-made emission, so the A/B is of the EMISSION ONLY.

    The heel context uses the well's REAL PS (its own visible heel), exactly as
    at deployment.  No label is read here.
    """
    out = {}
    with torch.no_grad():
        for wid in wids:
            if wid not in ds:
                continue
            w = Well(ds[wid])
            ps = int(w.kn[-1]) if len(w.kn) else 0
            ev = w.ev
            if len(ev) < 50:
                continue
            lo, hi = int(ev[0]), int(ev[-1]) + 1
            x = torch.from_numpy(lat_input(np, w, ps, lo, hi))[None].to(dev)
            ty = torch.from_numpy(w.twn.astype(np.float32))[None, None].to(dev)
            C, logsig = model(x, ty)
            C = C[0].float().cpu().numpy()                # (hi-lo, G)
            C = C[ev - lo]                                # suffix stations only
            out['C_' + wid] = C.astype(np.float16)
            out['g_' + wid] = w.grid.astype(np.float32)
            out['s_' + wid] = logsig[0].float().cpu().numpy()[ev - lo].astype(np.float16)
            print('[export] %-10s C %s  grid %d  logsig med %.3f  %.0fs'
                  % (wid, C.shape, len(w.grid), float(np.median(out['s_' + wid])),
                     time.time() - t0), flush=True)
    p = args.out + '_logC.npz'
    np.savez_compressed(p, **out)
    print('[export] wrote %s (%d wells, %.0f MB)  %.0fs'
          % (p, len([k for k in out if k.startswith('C_')]),
             os.path.getsize(p) / 1e6, time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--d', type=int, default=32)
    ap.add_argument('--block', type=int, default=40)
    ap.add_argument('--blocks_per_well', type=int, default=24)
    ap.add_argument('--wells_per_step', type=int, default=2)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--soft_sd', type=float, default=1.0, help='ft; soft CE target width')
    ap.add_argument('--logit_adjust', action='store_true',
                    help='ABLATION: subtract an empirical log p(TVT) during training')
    ap.add_argument('--n_eval', type=int, default=28)
    ap.add_argument('--rand_wells', type=int, default=20)
    ap.add_argument('--rand_seed', type=int, default=0)
    ap.add_argument('--max_train_wells', type=int, default=0)
    ap.add_argument('--out', default='/home/hice1/kpatel3009/scratch/rogii/repro/xattn_dl')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--export_only', default='',
                    help='skip training; load this ckpt and export logC for the eval wells')
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    torch.manual_seed(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('[dev] %s  torch %s' % (dev, torch.__version__), flush=True)
    print(__doc__.split('=== INTEGRITY')[0], flush=True)

    t0 = time.time()
    ds = load_dataset(data_root(), 'train')
    ds = {w: d for w, d in ds.items() if d.tvt_true is not None}
    print('[load] %d wells %.0fs' % (len(ds), time.time() - t0), flush=True)

    # ---- the eval split: EXACTLY the wells the harness scores; excluded here.
    ev_ids = [w for w in TAIL_WELLS if w in ds]
    for w in sorted(ds):
        if len(ev_ids) >= args.n_eval:
            break
        if w not in ev_ids:
            ev_ids.append(w)
    ev_ids = ev_ids[:args.n_eval]
    pool = [w for w in sorted(ds) if w not in set(ev_ids)]
    rnd = list(np.random.default_rng(args.rand_seed).choice(
        pool, size=min(args.rand_wells, len(pool)), replace=False)) if args.rand_wells else []
    held = set(ev_ids) | set(rnd)
    tr_ids = [w for w in sorted(ds) if w not in held]
    if args.max_train_wells:
        tr_ids = tr_ids[:args.max_train_wells]
    print('[split] train %d | eval(smoke) %d | eval(random) %d  -- NO OVERLAP: %s'
          % (len(tr_ids), len(ev_ids), len(rnd), not (set(tr_ids) & held)), flush=True)
    json.dump({'train': tr_ids, 'smoke': ev_ids, 'rand': [str(x) for x in rnd]},
              open(args.out + '_split.json', 'w'))

    model = None
    if args.export_only:
        ck = torch.load(args.export_only, map_location=dev)
        model = build_model(torch, nn, d=ck['args']['d'],
                            log_temp0=np.log(ck['args']['block'])).to(dev)
        model.load_state_dict(ck['sd']); model.eval()
        export_logC(torch, np, model, ds, ev_ids + [str(x) for x in rnd], dev, args, t0)
        return

    # VALIDATION is carved out of the TRAIN wells -- never the eval wells, so no
    # tuning happens on anything the falsifier scores.
    va_ids = tr_ids[::18][:40]
    tr_ids = [w for w in tr_ids if w not in set(va_ids)]
    W = {w: Well(ds[w]) for w in tr_ids}
    V = {w: Well(ds[w]) for w in va_ids}
    print('[prep] %d train / %d val wells %.0fs' % (len(W), len(V), time.time() - t0),
          flush=True)

    # empirical log p(TVT) for the logit-adjust ablation
    prior = None
    if args.logit_adjust:
        allt = np.concatenate([w.tvt[np.isfinite(w.tvt)] for w in W.values()])
        lo, hi = np.percentile(allt, [0.1, 99.9])
        hist, edges = np.histogram(allt, bins=200, range=(lo, hi))
        prior = (edges[:-1] + np.diff(edges) / 2, np.log(hist + 1.0) - np.log(hist.sum() + 200.0))
        print('[prior] logit-adjust ON (empirical log p(TVT), 200 bins %.1f..%.1f)'
              % (lo, hi), flush=True)

    model = build_model(torch, nn, d=args.d, log_temp0=np.log(args.block)).to(dev)
    npar = sum(p.numel() for p in model.parameters())
    print('[model] %d params  log_temp init %.3f (= ln L, block emission starts as'
          ' the per-station MEAN log-lik)' % (npar, np.log(args.block)), flush=True)
    # the calibration scalars get a much larger LR: they must travel far (the raw
    # per-station sum is ~tau_eff too sharp) and they are only 33 numbers.
    cal = [model.log_temp, model.logw]
    cal_ids = {id(p) for p in cal}
    body = [p for p in model.parameters() if id(p) not in cal_ids]
    opt = torch.optim.AdamW([{'params': body, 'lr': args.lr},
                             {'params': cal, 'lr': args.lr * 30, 'weight_decay': 0.0}],
                            lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)

    L = args.block

    def block_ce(w, ps, rng_, k=16, grad=True):
        """CE of the BLOCK emission (what the decoder actually consumes) against a
        soft target at the block's mean true TVT.  Returns (loss, n)."""
        if w.tvt is None or w.n < 4 * L:
            return None
        starts = np.arange(ps + 1, w.n - L, L)
        if len(starts) == 0:
            return None
        sel = rng_.choice(starts, size=min(k, len(starts)), replace=False)
        fin = [s for s in sel if np.isfinite(w.tvt[s:s + L]).all()]
        if not fin:
            return None
        lo_i = int(min(fin)); hi_i = int(max(fin)) + L
        x = torch.from_numpy(lat_input(np, w, ps, lo_i, hi_i))[None].to(dev)
        ty = torch.from_numpy(w.twn.astype(np.float32))[None, None].to(dev)
        C, _ = model(x, ty)
        idx = [np.arange(s - lo_i, s - lo_i + L) for s in fin]
        bl = torch.stack([C[0, torch.as_tensor(ii, device=dev)].sum(0) for ii in idx])
        if prior is not None:
            lp = np.interp(w.grid, prior[0], prior[1])
            bl = bl + torch.from_numpy((L * lp).astype(np.float32)).to(dev)[None]
        tgt_t = np.array([np.nanmean(w.tvt[s:s + L]) for s in fin])
        dd = (w.grid[None, :] - tgt_t[:, None]) / args.soft_sd
        tg = np.exp(-0.5 * dd * dd)
        tg = tg / np.maximum(tg.sum(1, keepdims=True), 1e-30)
        tgt = torch.from_numpy(tg.astype(np.float32)).to(dev)
        return -(tgt * torch.log_softmax(bl, dim=1)).sum(1).mean()

    def val_ce():
        model.eval(); r = np.random.default_rng(1234); tot = 0.0; n = 0
        with torch.no_grad():
            for wid, w in V.items():
                lo_ps = max(int(0.10 * w.n), 50); hi_ps = min(int(0.60 * w.n), w.n - 2 * L)
                if hi_ps <= lo_ps:
                    continue
                l = block_ce(w, int(r.integers(lo_ps, hi_ps)), r, k=16)
                if l is not None:
                    tot += float(l); n += 1
        model.train()
        return tot / max(n, 1)

    print('[val] CE before training: %.4f   (uniform ~%.2f, soft-target floor ~2.1)'
          % (val_ce(), np.log(1800)), flush=True)
    steps = 0
    for ep in range(args.epochs):
        order = rng.permutation(tr_ids)
        tot, nb = 0.0, 0
        for si in range(0, len(order), args.wells_per_step):
            opt.zero_grad()
            loss_acc = 0.0
            for wid in order[si:si + args.wells_per_step]:
                w = W[wid]
                if w.tvt is None or w.n < 4 * L:
                    continue
                # ---- multi-PS augmentation: a random PS => a random heel ctx
                lo_ps = max(int(0.10 * w.n), 50)
                hi_ps = min(int(0.60 * w.n), w.n - 2 * L)
                if hi_ps <= lo_ps:
                    continue
                ps = int(rng.integers(lo_ps, hi_ps))
                # block emission = SUM of C over the block's stations: exactly what
                # the decoder consumes, so CE calibrates the object actually used.
                loss = block_ce(w, ps, rng, k=args.blocks_per_well)
                if loss is None:
                    continue
                (loss / args.wells_per_step).backward()
                loss_acc += float(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss_acc; nb += 1; steps += 1
            if steps % 50 == 0:
                # ln(G) is the CE of a UNIFORM prediction: the model is worse than
                # knowing nothing until CE drops below it.  The soft-target entropy
                # floor is ~ln(sqrt(2*pi*e)*soft_sd/dt) ~ 1.5 nats.
                print('[train] ep %d step %d  CE %.4f  (uniform ~%.2f)  log_temp %.3f  %.0fs'
                      % (ep, steps, tot / max(nb, 1), np.log(1800),
                         float(model.log_temp), time.time() - t0), flush=True)
        vc = val_ce()
        print('[epoch] %d  trainCE %.4f  VAL CE %.4f  log_temp %.3f  %.0fs  %s'
              % (ep, tot / max(nb, 1), vc, float(model.log_temp), time.time() - t0,
                 'LEARNING' if vc < np.log(1800) else '*** WORSE THAN UNIFORM ***'),
              flush=True)
        torch.save({'sd': model.state_dict(), 'args': vars(args)}, args.out + '_ck.pt')
    print('[done] saved %s_ck.pt  %.0fs' % (args.out, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
