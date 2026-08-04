#!/usr/bin/env python
"""S1, DECODER-FREE: does the LEARNED emission beat the HAND-MADE one AS AN
EMISSION?

The decoded RMSE conflates the emission with the dynamics, the frame, the
projection and the ensemble.  This scores the emission ALONE, on the exact
object the decoder consumes -- the BLOCK log-emission over TVT -- with the same
blocks, the same wells and the same soft targets for every variant:

    CE = -sum_t target(t) * log softmax_t( sum_{i in block} logC[i, t] )

Baselines that make the number interpretable:
    uniform      ln(G) ~ 7.5   -- knowing NOTHING
    floor        ~2.1          -- the soft target's own entropy (sd=1 ft, dt=0.5)
and the hand-made emission is swept over tau, so the learned model is compared
against the hand model AT ITS OWN BEST CALIBRATION, not against a strawman.
Cross-entropy calibrates sharpness for free, so comparing a CE-trained model to
an UNTEMPERED hand emission would be rigged.

Wells here are the DL run's VALIDATION wells (carved from train, never the eval
wells), read from the *_split.json the training wrote.
"""
import os, sys, json, argparse
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from tvt.io import load_dataset, data_root
from rogii_xattn_dl import Well, lat_input, build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ck', default='/home/hice1/kpatel3009/scratch/rogii/repro/xattn_dl_s2_ck.pt')
    ap.add_argument('--split', default='/home/hice1/kpatel3009/scratch/rogii/repro/xattn_dl_s2_split.json')
    ap.add_argument('--n_wells', type=int, default=40)
    ap.add_argument('--block', type=int, default=40)
    ap.add_argument('--blocks', type=int, default=24)
    ap.add_argument('--soft_sd', type=float, default=1.0)
    args = ap.parse_args()

    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    import torch.nn as nn
    ck = torch.load(args.ck, map_location=dev)
    model = build_model(torch, nn, d=ck['args']['d'], log_temp0=np.log(ck['args']['block'])).to(dev)
    model.load_state_dict(ck['sd']); model.eval()

    sp = json.load(open(args.split))
    # the DL training carved val as tr_ids[::18][:40] AFTER excluding eval wells
    va = sp['train'][::18][:40][:args.n_wells]
    ds = load_dataset(data_root(), 'train')
    print('[val] %d wells (from %s)' % (len(va), os.path.basename(args.split)), flush=True)

    L = args.block
    TAUS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    acc = {('hand', t): [] for t in TAUS}
    acc[('learned', 1)] = []
    acc[('uniform', 1)] = []
    rng = np.random.default_rng(1234)

    for wid in va:
        if wid not in ds:
            continue
        w = Well(ds[wid])
        if w.tvt is None or w.n < 4 * L:
            continue
        lo_ps = max(int(0.10 * w.n), 50); hi_ps = min(int(0.60 * w.n), w.n - 2 * L)
        if hi_ps <= lo_ps:
            continue
        ps = int(rng.integers(lo_ps, hi_ps))
        starts = np.arange(ps + 1, w.n - L, L)
        if len(starts) == 0:
            continue
        sel = rng.choice(starts, size=min(args.blocks, len(starts)), replace=False)
        fin = [int(s) for s in sel if np.isfinite(w.tvt[s:s + L]).all()]
        if not fin:
            continue
        G = w.grid

        # ---- soft targets
        tgt_t = np.array([np.nanmean(w.tvt[s:s + L]) for s in fin])
        dd = (G[None, :] - tgt_t[:, None]) / args.soft_sd
        tg = np.exp(-0.5 * dd * dd)
        tg = tg / np.maximum(tg.sum(1, keepdims=True), 1e-30)

        def ce(bl):
            m = bl.max(1, keepdims=True)
            ls = bl - m - np.log(np.exp(bl - m).sum(1, keepdims=True))
            return float(np.mean(-(tg * ls).sum(1)))

        # ---- HAND emission, exactly as the incumbent forms it -------------
        # gs from the heel with fillna(0), and GR_tw evaluated on the SAME grid.
        kn = w.kn[w.kn <= ps]
        tw_at_k = np.interp(w.tvt_in[kn], w.tw_tvt, w.tw_gr)
        graw = np.nan_to_num(ds[wid].features['GR'].to_numpy(float)[kn])
        gs = float(np.clip(np.nanstd(graw - tw_at_k), 10., 60.))
        eg = np.interp(G, w.tw_tvt, w.tw_gr)                 # (G,)
        base = np.zeros((len(fin), len(G)))
        for j, s in enumerate(fin):
            d = (w.gr[s:s + L][:, None] - eg[None, :]) / gs
            base[j] = -0.5 * np.minimum(d * d, 600.).sum(0)
        for t in TAUS:
            acc[('hand', t)].append(ce(base / t))
        acc[('uniform', 1)].append(ce(np.zeros_like(base)))

        # ---- LEARNED emission --------------------------------------------
        with torch.no_grad():
            lo_i = int(min(fin)); hi_i = int(max(fin)) + L
            x = torch.from_numpy(lat_input(np, w, ps, lo_i, hi_i))[None].to(dev)
            ty = torch.from_numpy(w.twn.astype(np.float32))[None, None].to(dev)
            C = model(x, ty)[0][0].float().cpu().numpy()
        bl = np.stack([C[s - lo_i:s - lo_i + L].sum(0) for s in fin])
        acc[('learned', 1)].append(ce(bl))

        # ---- PER-STATION CONTRAST: how much does the emission vary across TVT
        # at ONE station?  This is what the decoder multiplies ~4840 times.  A
        # block-CE-calibrated emission can look good per block yet be ~flat per
        # station -- and then the chained product carries no information and the
        # decode is pure dead-reckoning drift.
        sp_h = float(np.mean(np.std(-0.5 * np.minimum(
            ((w.gr[fin[0]:fin[0] + L][:, None] - eg[None, :]) / gs) ** 2, 600.), axis=1)))
        sp_l = float(np.mean(np.std(C[fin[0] - lo_i:fin[0] - lo_i + L], axis=1)))
        acc.setdefault(('spread_hand', 1), []).append(sp_h)
        acc.setdefault(('spread_learned', 1), []).append(sp_l)

    print('\n=== S1 (decoder-free): CE of the BLOCK emission over TVT ===')
    print('    lower is better.  uniform = knowing nothing.  floor ~2.1.')
    print('   %-16s %10s' % ('emission', 'CE'))
    print('   %-16s %10.4f' % ('uniform', np.mean(acc[('uniform', 1)])))
    best = None
    for t in TAUS:
        v = float(np.mean(acc[('hand', t)]))
        print('   %-16s %10.4f' % ('hand tau=%d' % t, v))
        if best is None or v < best[1]:
            best = ('hand tau=%d' % t, v)
    lv = float(np.mean(acc[('learned', 1)]))
    print('   %-16s %10.4f' % ('LEARNED', lv))
    print('\n=== VERDICT ===')
    print('   best hand : %-14s CE %.4f' % (best[0], best[1]))
    print('   learned   : %-14s CE %.4f' % ('', lv))
    print('   %s' % ('*** LEARNED BEATS the best-calibrated hand emission by %.4f nats ***'
                     % (best[1] - lv) if lv < best[1] else
                     '*** LEARNED LOSES to the best-calibrated hand emission by %.4f nats ***'
                     % (lv - best[1])))
    u = float(np.mean(acc[('uniform', 1)]))
    print('   information captured vs uniform:  hand %.3f nats | learned %.3f nats'
          % (u - best[1], u - lv))

    sh = float(np.mean(acc[('spread_hand', 1)])); sl = float(np.mean(acc[('spread_learned', 1)]))
    print('\n=== PER-STATION CONTRAST (sd of log-emission across the TVT grid) ===')
    print('   hand (tau=1, as the incumbent runs it): %.5f nats/station' % sh)
    print('   LEARNED                               : %.5f nats/station' % sl)
    print('   ratio hand/learned                    : %.1fx' % (sh / max(sl, 1e-12)))
    print('   The decoder multiplies this ~4840 times.  Block-CE calibrates the')
    print('   BLOCK marginal; it does NOT ask the emission to stay informative')
    print('   per station.  If the learned emission is orders of magnitude')
    print('   flatter per station, the chained product carries ~nothing and the')
    print('   decode degenerates to dead reckoning -- regardless of a better CE.')


if __name__ == '__main__':
    main()
