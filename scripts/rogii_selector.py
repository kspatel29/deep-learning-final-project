#!/usr/bin/env python
"""PF-CONFIDENCE SELECTOR for ROGII TVT (full-773, honest CV).

CRUX HYPOTHESIS: the GR-matching PF family branch-FLIPS on the tail wells;
the GR-free structure predictor is right exactly there but wrong (blowups)
elsewhere.  A prior router on prediction-DISAGREEMENT failed (disagreement is
large in BOTH cases).  The fix tested here: gate on the PF's OWN posterior
CONFIDENCE (spread / multimodality of the 128-seed cloud, computed per STATION,
truth-free).  On true branch-flip stations the seed cloud is SPREAD/multimodal
("about to flip"); on grfree-blowup wells the PF is CONFIDENT and correct.

Pipeline:
 1. Load per-station PF-confidence features (conf_perrow_full.npz) + join
    grfree / gridhmm / tl by id.
 2. Build GR-family blend (OOF-NNLS base,dip,tl) and GR-free predictor
    (OOF-NNLS grfree(3)+gridhmm).
 3. DECISIVE DIAGNOSTIC: AUC of each confidence feature for
    "grfree-should-win", per STATION and per WELL.  AUC~0.5 => hypothesis dead;
    >0.7 => this is the selector.
 4. GATE: per-station & per-well soft weight g in [0,1] between GR and GF as a
    function of confidence -- hand threshold AND GroupKFold(well) LGBM on the
    confidence features ONLY.  Honest OOF + matched no-info controls
    (2-way global NNLS blend; gate learned from PERMUTED features).
 5. Score full-773 pooled RMSE vs the 8.6492 champion blend and the 5.28 oracle;
    report the fraction of the 8.65->5.28 gap banked.

LEAKAGE: confidence features are pure PF internals (seed spread), NEVER truth.
All blend weights + gate models fit OOF under GroupKFold by well; truth used
only to build the g* target / grfree-should-win label / final scoring.
"""
from __future__ import annotations
import argparse, json, numpy as np
from scipy.optimize import nnls
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

CONF_ST = ['md_since_ps',
           'cf_base_std', 'cf_base_wstd', 'cf_base_iqr', 'cf_base_gapratio',
           'cf_base_bimod', 'cf_base_meandev',
           'cf_dip_std', 'cf_dip_wstd', 'cf_dip_iqr', 'cf_dip_gapratio',
           'cf_dip_bimod', 'cf_dip_meandev']


def rmse(e):
    return float(np.sqrt(np.mean(np.asarray(e, float) ** 2)))


def pooled(pred, truth):
    return rmse(pred - truth)


def join_by_id(master_id, path, keys):
    z = np.load(path, allow_pickle=True)
    zid = z['id'].astype(str)
    pos = {i: k for k, i in enumerate(zid)}
    idx = np.array([pos.get(i, -1) for i in master_id])
    out = {}
    for src, dst in keys:
        v = z[src].astype(float)
        col = np.where(idx >= 0, v[idx.clip(min=0)], np.nan)
        out[dst] = col
    return out, (idx >= 0)


def oof_nnls(cols, names, truth, well, splits):
    A = np.column_stack([cols[n] for n in names])
    pred = np.full(len(truth), np.nan)
    for tr, te in splits:
        w, _ = nnls(A[tr], truth[tr])
        pred[te] = A[te] @ w
    return pred


def per_well_sse(pred, truth, well):
    order = np.argsort(well, kind='stable')
    w = well[order]; e2 = (pred - truth)[order] ** 2
    bnd = np.concatenate([[0], np.nonzero(w[1:] != w[:-1])[0] + 1, [len(w)]])
    ids, sse, nrow = [], [], []
    for i in range(len(bnd) - 1):
        sl = slice(bnd[i], bnd[i + 1])
        ids.append(w[sl][0]); sse.append(e2[sl].sum()); nrow.append(sl.stop - sl.start)
    return np.array(ids), np.array(sse), np.array(nrow), order, bnd


def main():
    ap = argparse.ArgumentParser()
    R = '/home/hice1/kpatel3009/scratch/rogii'
    ap.add_argument('--conf', default=R + '/learned/conf_perrow_full.npz')
    ap.add_argument('--grfree', default=R + '/repro/grfree_full_perrow.npz')
    ap.add_argument('--gridhmm', default=R + '/repro/gridhmm_full_perrow.npz')
    ap.add_argument('--tl', default=R + '/learned/full/learned_track_oof.npz')
    ap.add_argument('--conf_scalars', default=R + '/learned/conf_scalars_full.json')
    ap.add_argument('--out', default=R + '/learned/selector_report.json')
    args = ap.parse_args()
    import lightgbm as lgb

    z = np.load(args.conf, allow_pickle=True)
    mid = z['id'].astype(str)
    well = z['well'].astype(str)
    truth = z['truth'].astype(float)
    cols = {'base': z['pred_base'].astype(float), 'dip': z['pred_dip'].astype(float)}
    conf = {k: z[k].astype(float) for k in CONF_ST if k in z.files}
    n = len(truth)
    print('[load] conf rows=%d wells=%d  conf_feats=%s' % (n, len(np.unique(well)), list(conf)))

    gf, ok = join_by_id(mid, args.grfree, [('grfree_surf', 'grfree_surf'),
        ('grfree_med', 'grfree_med'), ('grfree_line', 'grfree_line')])
    cols.update(gf)
    gh, _ = join_by_id(mid, args.gridhmm, [('pred_m0', 'gh_m0'), ('pred_m2', 'gh_m2')])
    cols.update(gh)
    tl, _ = join_by_id(mid, args.tl, [('tl_oof', 'tl')])
    cols.update(tl)
    # fill any nan predictor with base (dense/honest)
    for k in list(cols):
        bad = ~np.isfinite(cols[k]); cols[k][bad] = cols['base'][bad]
    for k in conf:
        conf[k] = np.nan_to_num(conf[k], nan=0.0, posinf=0.0, neginf=0.0)

    # per-well scalars (Neff etc) broadcast to rows
    try:
        sc = {r['wid']: r for r in json.load(open(args.conf_scalars))}
        for key in ('base_Neff', 'dip_Neff', 'base_lik_spread', 'dip_lik_spread',
                    'base_lik_gap', 'dip_lik_gap'):
            conf[key] = np.array([float(sc.get(w, {}).get(key) or 0.0) for w in well])
    except Exception as e:
        print('[warn] conf scalars skipped: %r' % e)
    feat_names = list(conf)
    F = np.column_stack([conf[k] for k in feat_names])

    # ---- honest GroupKFold splits by well ----
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(np.zeros(n), truth, groups=well))

    # ---- GR family blend and GR-free predictor (OOF) ----
    GR = oof_nnls(cols, ['base', 'dip', 'tl'], truth, well, splits)
    GF = oof_nnls(cols, ['grfree_surf', 'grfree_med', 'grfree_line', 'gh_m0', 'gh_m2'],
                  truth, well, splits)
    # champion S4 blend (recompute for sanity vs 8.6492)
    S4names = ['base', 'dip', 'tl', 'grfree_surf', 'grfree_med', 'grfree_line', 'gh_m0', 'gh_m2']
    S4 = oof_nnls(cols, S4names, truth, well, splits)
    print('\n=== reference predictors (pooled RMSE) ===')
    print('  GR blend (base,dip,tl)        %8.4f' % pooled(GR, truth))
    print('  GF blend (grfree3+gridhmm)    %8.4f' % pooled(GF, truth))
    print('  S4 champion (recomputed)      %8.4f   [target 8.6492]' % pooled(S4, truth))

    # per-well oracle over the 5 richest set (5.28 target) and over {GR,GF}
    def oracle(names):
        wid, _, nrow, order, bnd = per_well_sse(cols['base'], truth, well)
        P = {nm: cols[nm][order] for nm in names}; t = truth[order]
        sse = sum(min(np.sum((P[nm][slice(bnd[i], bnd[i+1])] - t[slice(bnd[i], bnd[i+1])])**2)
                      for nm in names) for i in range(len(bnd)-1))
        return float(np.sqrt(sse / n))
    orc_all = oracle(S4names)
    print('  per-well ORACLE {all 8 fam}   %8.4f   [target 5.2779]' % orc_all)

    GAP = pooled(S4, truth) - orc_all

    # ============================================================
    # DECISIVE DIAGNOSTIC -- AUC of confidence features
    # ============================================================
    disag = np.abs(GF - GR)
    # per-station label: GF closer to truth than GR (grfree-should-win here)
    y_st = (np.abs(GF - truth) < np.abs(GR - truth)).astype(int)
    print('\n' + '=' * 70)
    print('DECISIVE DIAGNOSTIC 1: per-STATION AUC of "grfree-should-win"')
    print('  base rate grfree-wins/station = %.3f   (n=%d)' % (y_st.mean(), n))
    print('=' * 70)
    # meaningful-disagreement subset (gate matters only where GR!=GF)
    thr = np.percentile(disag, 50)
    sub = disag > thr
    print('  [subset: |GF-GR| > median=%.2f ft, n=%d, base rate %.3f]'
          % (thr, sub.sum(), y_st[sub].mean()))
    rows = []
    for k in feat_names:
        s = conf[k]
        try:
            a_all = roc_auc_score(y_st, s)
            a_sub = roc_auc_score(y_st[sub], s[sub])
        except Exception:
            a_all = a_sub = float('nan')
        rows.append((k, a_all, a_sub))
    rows.sort(key=lambda r: -abs(r[2] - 0.5))
    print('  %-18s %8s %8s' % ('feature', 'AUC_all', 'AUC_disag'))
    for k, a, s in rows:
        print('  %-18s %8.3f %8.3f  %s' % (k, a, s, '<<<' if abs(s-0.5) > 0.15 else ''))

    # per-WELL diagnostic
    wid, sse_gr, nrow, order, bnd = per_well_sse(GR, truth, well)
    _, sse_gf, _, _, _ = per_well_sse(GF, truth, well)
    y_well = (sse_gf < sse_gr).astype(int)
    print('\nDIAGNOSTIC 2: per-WELL AUC of "grfree-should-win" (well-SSE)')
    print('  base rate grfree-wins/well = %.3f   (n_wells=%d)' % (y_well.mean(), len(wid)))
    # aggregate conf per well (mean, tail=last 20%%, max)
    wpos = {w: i for i, w in enumerate(wid)}
    aggs = {}
    conf_ord = {k: conf[k][order] for k in feat_names}
    for k in feat_names:
        mean = np.zeros(len(wid)); tail = np.zeros(len(wid)); mx = np.zeros(len(wid))
        for i in range(len(bnd) - 1):
            sl = slice(bnd[i], bnd[i + 1]); a = conf_ord[k][sl]
            mean[i] = a.mean(); mx[i] = a.max()
            tail[i] = a[-max(1, len(a) // 5):].mean()
        aggs[k + '_mean'] = mean; aggs[k + '_tail'] = tail; aggs[k + '_max'] = mx
    wrows = []
    for k, v in aggs.items():
        try:
            wrows.append((k, roc_auc_score(y_well, v)))
        except Exception:
            pass
    wrows.sort(key=lambda r: -abs(r[1] - 0.5))
    print('  top per-well aggregates:')
    for k, a in wrows[:12]:
        print('    %-24s AUC %.3f  %s' % (k, a, '<<<' if abs(a-0.5) > 0.12 else ''))

    best_auc_st = max(abs(s - 0.5) for _, _, s in rows) + 0.5
    best_auc_well = max(abs(a - 0.5) for _, a in wrows) + 0.5
    print('\n>>> BEST per-station AUC=%.3f  best per-well AUC=%.3f' % (best_auc_st, best_auc_well))
    alive = (best_auc_st > 0.60) or (best_auc_well > 0.65)
    print('>>> HYPOTHESIS %s' % ('ALIVE' if alive else 'DEAD (AUC~0.5)'))

    report = {'GR': pooled(GR, truth), 'GF': pooled(GF, truth), 'S4': pooled(S4, truth),
              'oracle_all': orc_all, 'gap': GAP,
              'auc_station': {k: s for k, _, s in rows},
              'auc_well': {k: a for k, a in wrows},
              'best_auc_station': best_auc_st, 'best_auc_well': best_auc_well}

    # ============================================================
    # GATES (only meaningful if alive, but compute regardless -- honest)
    # ============================================================
    def score_gate(g, A, B):
        g = np.clip(g, 0, 1)
        return pooled((1 - g) * A + g * B, truth)

    def gate_oracle(A, B):
        d = B - A
        g = np.where(np.abs(d) > 1e-9, (truth - A) / np.where(np.abs(d) > 1e-9, d, 1.0), 0.0)
        return np.clip(g, 0, 1)

    print('\n' + '=' * 70)
    print('GATE  (per-station soft weight g:  pred = (1-g)*GR + g*GF)')
    print('=' * 70)
    # 2-way global NNLS blend = matched NO-INFO control (best constant weighting)
    two = oof_nnls({'GR': GR, 'GF': GF}, ['GR', 'GF'], truth, well, splits)
    print('  GR standalone                 %8.4f' % pooled(GR, truth))
    print('  no-info: 2-way global NNLS    %8.4f  (control)' % pooled(two, truth))
    gstar_st = gate_oracle(GR, GF)
    print('  per-station gate ORACLE       %8.4f  (ceiling, NOT legal)' % score_gate(gstar_st, GR, GF))

    LGB = dict(n_estimators=300, num_leaves=31, learning_rate=0.03, subsample=0.8,
               colsample_bytree=0.8, min_child_samples=40, verbose=-1, n_jobs=8)

    # honest per-STATION learned gate on CONF features only
    ghat_st = np.full(n, np.nan)
    for tr, te in splits:
        reg = lgb.LGBMRegressor(**LGB)
        reg.fit(F[tr], gstar_st[tr])
        ghat_st[te] = reg.predict(F[te])
    print('  learned per-STATION gate      %8.4f  (conf features, OOF)'
          % score_gate(ghat_st, GR, GF))

    # matched control: same pipeline on PERMUTED conf features
    rng = np.random.default_rng(0)
    Fp = F[rng.permutation(n)]
    ghat_perm = np.full(n, np.nan)
    for tr, te in splits:
        reg = lgb.LGBMRegressor(**LGB); reg.fit(Fp[tr], gstar_st[tr])
        ghat_perm[te] = reg.predict(Fp[te])
    print('  control: gate on PERMUTED ftr %8.4f' % score_gate(ghat_perm, GR, GF))

    # honest per-WELL learned gate (one g per well)
    Xw = np.column_stack([aggs[k] for k in aggs])
    gstar_well = np.zeros(len(wid))
    GRo, GFo, to = GR[order], GF[order], truth[order]
    for i in range(len(bnd) - 1):
        sl = slice(bnd[i], bnd[i + 1]); a = GFo[sl] - GRo[sl]; r = to[sl] - GRo[sl]
        den = float(np.dot(a, a)); gstar_well[i] = np.clip(np.dot(a, r)/den, 0, 1) if den > 1e-9 else 0.0
    kf = GroupKFold(n_splits=5)
    ghat_well = np.zeros(len(wid))
    for tr, te in kf.split(Xw, gstar_well, groups=np.arange(len(wid))):
        reg = lgb.LGBMRegressor(**LGB); reg.fit(Xw[tr], gstar_well[tr]); ghat_well[te] = reg.predict(Xw[te])
    ghat_well = np.clip(ghat_well, 0, 1)
    g_broadcast = np.zeros(n)
    for i in range(len(bnd) - 1):
        g_broadcast[order[bnd[i]:bnd[i + 1]]] = ghat_well[i]
    print('  learned per-WELL gate         %8.4f  (conf aggregates, OOF)'
          % score_gate(g_broadcast, GR, GF))

    # hand threshold on best single per-station conf feature
    bestk = rows[0][0]; bs = conf[bestk]
    # direction: high feature -> trust GF? decide by AUC sign
    sgn = 1.0 if rows[0][2] > 0.5 else -1.0
    q = np.quantile(sgn * bs, np.linspace(0.5, 0.95, 10))
    best_hand = (999, None)
    for t_ in q:
        g = (sgn * bs > t_).astype(float)
        r_ = score_gate(g, GR, GF)
        if r_ < best_hand[0]:
            best_hand = (r_, t_)
    print('  hand-threshold on %-12s %8.4f  (single feature %s)'
          % (bestk, best_hand[0], bestk))

    # ---- Construction B: nudge the CHAMPION S4 toward GF (residual gate) ----
    print('\n--- Construction B: gate between S4 champion and GF ---')
    gstar_b = gate_oracle(S4, GF)
    print('  per-station gate ORACLE (S4->GF) %8.4f' % score_gate(gstar_b, S4, GF))
    ghat_b = np.full(n, np.nan)
    for tr, te in splits:
        reg = lgb.LGBMRegressor(**LGB); reg.fit(F[tr], gstar_b[tr]); ghat_b[te] = reg.predict(F[te])
    scoreB = score_gate(ghat_b, S4, GF)
    print('  learned per-STATION gate (S4->GF) %8.4f  (conf, OOF)' % scoreB)

    best_gate = min(score_gate(ghat_st, GR, GF), score_gate(g_broadcast, GR, GF), scoreB)
    banked = (pooled(S4, truth) - best_gate) / GAP if GAP > 0 else 0.0
    print('\n' + '=' * 70)
    print('VERDICT: champion S4=%.4f  best honest conf-gate=%.4f  oracle=%.4f'
          % (pooled(S4, truth), best_gate, orc_all))
    print('  fraction of 8.65->5.28 gap banked = %.1f%%' % (100 * banked))
    print('=' * 70)
    report.update({'two_way_nnls': pooled(two, truth),
                   'gate_oracle_station': score_gate(gstar_st, GR, GF),
                   'gate_learned_station': score_gate(ghat_st, GR, GF),
                   'gate_perm_control': score_gate(ghat_perm, GR, GF),
                   'gate_learned_well': score_gate(g_broadcast, GR, GF),
                   'gate_hand': best_hand[0],
                   'gate_B_S4toGF': scoreB, 'best_gate': best_gate, 'banked_frac': banked})
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=1)
    print('wrote %s' % args.out)


if __name__ == '__main__':
    main()
