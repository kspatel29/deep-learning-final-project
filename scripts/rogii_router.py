#!/usr/bin/env python
"""LEARNED PER-WELL ROUTER over the family set (honest GroupKFold CV).

A small LightGBM model picks (or soft-weights) which prediction family to use
per well, from OBSERVABLE per-well features only (NO truth): heel/trajectory
geometry, the surface dip estimate r_hat, the realised PF dips, and family
mutual-DISAGREEMENT statistics (branch-flip wells reveal themselves as large
GR-family vs GR-free disagreement). Target = which family has min per-well SSE.
Trained under GroupKFold so no well routes itself; banks part of the
7.88 -> oracle gap.

Observable features only. Truth used solely to (a) build the training label
argmin and (b) score. The routed pick at inference uses NO truth.
"""
from __future__ import annotations
import argparse, json, numpy as np
from sklearn.model_selection import GroupKFold

FAMILIES = ['base', 'dip', 'tl', 'grfree_surf', 'grfree_med', 'grfree_line']


def rmse(e):
    return float(np.sqrt(np.mean(np.asarray(e, float) ** 2)))


def load_cols(dip_p, tl_p, grfree_p):
    dip = np.load(dip_p, allow_pickle=True)
    tl = np.load(tl_p, allow_pickle=True)
    did = dip['id'].astype(str)
    assert np.array_equal(did, tl['id'].astype(str))
    truth = dip['truth'].astype(float)
    cols = {'base': dip['pred_base'].astype(float),
            'dip': dip['pred_dip'].astype(float),
            'tl': tl['tl_oof'].astype(float)}
    well = dip['well'].astype(str)
    # GR-match CONFIDENCE aux features (per row) -- how well the PF matched GR.
    aux = {k: tl[k].astype(float) for k in ('likpf_scale5', 'pf_ancc', 'md_since')
           if k in tl.files}
    gf = np.load(grfree_p, allow_pickle=True)
    gid = gf['id'].astype(str)
    pos = {i: k for k, i in enumerate(gid)}
    idx = np.array([pos.get(i, -1) for i in did])
    for key in ('grfree_surf', 'grfree_med', 'grfree_line'):
        v = gf[key].astype(float)
        col = np.where(idx >= 0, v[idx.clip(min=0)], np.nan)
        bad = ~np.isfinite(col); col[bad] = cols['base'][bad]
        cols[key] = col
    return cols, truth, well, aux


def per_well_groups(well):
    order = np.argsort(well, kind='stable')
    w = well[order]
    bnd = np.concatenate([[0], np.nonzero(w[1:] != w[:-1])[0] + 1, [len(w)]])
    return order, w, bnd


def build_wellframe(cols, truth, well, dipjson, aux=None):
    order, w, bnd = per_well_groups(well)
    P = {n: cols[n][order] for n in FAMILIES}
    t = truth[order]
    aux = {k: v[order] for k, v in (aux or {}).items()}
    jj = {r['wid']: r for r in json.load(open(dipjson))}
    wids, X, sse, feat_names = [], [], [], None
    for i in range(len(bnd) - 1):
        sl = slice(bnd[i], bnd[i + 1])
        wid = w[sl][0]; wids.append(wid)
        tt = t[sl]
        s = np.array([np.sum((P[nm][sl] - tt) ** 2) for nm in FAMILIES])
        sse.append(s)
        # ---- OBSERVABLE disagreement features (no truth) ----
        b, d, l, gs, gm, gl = (P[nm][sl] for nm in FAMILIES)
        disag = [
            np.mean(np.abs(b - gs)), np.std(b - gs),
            np.mean(np.abs(d - gs)), np.mean(np.abs(b - gm)),
            np.mean(np.abs(b - l)), np.mean(np.abs(gs - gl)),
            np.std(np.vstack([b, d, l, gs, gm, gl]), axis=0).mean(),
            np.mean(np.abs(b - d)),
        ]
        # ---- observable geometry from dip json ----
        r = jj.get(wid, {})
        geom = [r.get('n_ev', len(tt)), r.get('dMD', np.nan), r.get('r_hat', np.nan),
                r.get('realised_base', np.nan), r.get('realised_dip', np.nan),
                r.get('cmd_dip', np.nan)]
        rb = r.get('realised_base', np.nan); rh = r.get('r_hat', np.nan)
        geom.append((rb - rh) if np.isfinite(rb) and np.isfinite(rh) else np.nan)
        # ---- GR-match confidence aggregates (per well, observable) ----
        conf, conf_names = [], []
        for k in ('likpf_scale5', 'pf_ancc', 'md_since'):
            if k in aux:
                a = aux[k][sl]
                conf += [np.nanmean(a), np.nanstd(a), np.nanmean(a[-max(1, len(a) // 5):])]
                conf_names += [k + '_mean', k + '_std', k + '_tail']
        X.append(disag + geom + conf)
        if feat_names is None:
            feat_names = ['ad_b_gs', 'sd_b_gs', 'ad_d_gs', 'ad_b_gm', 'ad_b_l',
                          'ad_gs_gl', 'std6_mean', 'ad_b_d',
                          'n_ev', 'dMD', 'r_hat', 'real_base', 'real_dip', 'cmd_dip',
                          'real_base_minus_rhat'] + conf_names
    return np.array(wids), np.array(X, float), np.array(sse), feat_names, order, bnd, P, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dip', default='/home/hice1/kpatel3009/scratch/rogii/learned/dip_perrow_full.npz')
    ap.add_argument('--tl', default='/home/hice1/kpatel3009/scratch/rogii/learned/full/learned_track_oof.npz')
    ap.add_argument('--grfree', default='/home/hice1/kpatel3009/scratch/rogii/repro/grfree_full_perrow.npz')
    ap.add_argument('--dipjson', default='/home/hice1/kpatel3009/scratch/rogii/learned/dipfull_excl0.json')
    args = ap.parse_args()
    import lightgbm as lgb

    cols, truth, well, aux = load_cols(args.dip, args.tl, args.grfree)
    wids, X, sse, feat_names, order, bnd, P, t = build_wellframe(cols, truth, well, args.dipjson, aux)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    n_rows = np.array([bnd[i + 1] - bnd[i] for i in range(len(bnd) - 1)])
    label = np.argmin(sse, axis=1)
    ntot = n_rows.sum()

    def pooled_from_pick(pick):
        s = sum(sse[i, pick[i]] for i in range(len(pick)))
        return float(np.sqrt(s / ntot))

    # reference ceilings
    single = {nm: float(np.sqrt(sse[:, k].sum() / ntot)) for k, nm in enumerate(FAMILIES)}
    print('=== standalone (per-well SSE pooled) ===')
    for nm in FAMILIES:
        print('  %-12s %8.4f' % (nm, single[nm]))
    print('per-well ORACLE (argmin family)     %8.4f' % pooled_from_pick(label))
    best_single = min(single, key=single.get)
    print('best single family: %s %.4f' % (best_single, single[best_single]))

    # ---- honest GroupKFold router ----
    gkf = GroupKFold(n_splits=5)
    groups = np.arange(len(wids))  # each well is its own group already (well-level rows)
    pick = np.zeros(len(wids), dtype=int)
    # GroupKFold needs >1 sample per group id to split by well; here rows==wells so
    # a plain KFold over wells is equivalent. Use KFold.
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in kf.split(X):
        clf = lgb.LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.03,
                                 subsample=0.8, colsample_bytree=0.8, min_child_samples=15,
                                 verbose=-1)
        clf.fit(X[tr], label[tr])
        pr = clf.predict(X[te])
        pick[te] = pr
    print('\n=== HONEST router (KFold-5 over wells, LightGBM argmin classifier) ===')
    print('routed pooled                        %8.4f' % pooled_from_pick(pick))
    print('  (vs best single %.4f, oracle %.4f)' % (single[best_single], pooled_from_pick(label)))
    acc = float(np.mean(pick == label))
    print('router class accuracy vs argmin: %.3f' % acc)

    # ---- soft router: inverse-SSE weighted regression -> per-well convex blend ----
    # target weights ~ softmax(-sse/scale); learn each with regression, renormalise.
    print('\n=== SOFT router (per-family regressors -> convex per-row blend) ===')
    W = np.exp(-(sse - sse.min(1, keepdims=True)) / (0.15 * sse.min(1, keepdims=True) + 1e-9))
    W = W / W.sum(1, keepdims=True)
    pred_w = np.zeros_like(W)
    for k in range(len(FAMILIES)):
        for tr, te in kf.split(X):
            reg = lgb.LGBMRegressor(n_estimators=300, num_leaves=31, learning_rate=0.03,
                                    subsample=0.8, colsample_bytree=0.8, min_child_samples=15,
                                    verbose=-1)
            reg.fit(X[tr], W[tr, k])
            pred_w[te, k] = reg.predict(X[te])
    pred_w = np.clip(pred_w, 0, None)
    pred_w = pred_w / (pred_w.sum(1, keepdims=True) + 1e-12)
    sse_soft = 0.0
    for i in range(len(wids)):
        sl = slice(bnd[i], bnd[i + 1])
        blend = sum(pred_w[i, k] * P[nm][sl] for k, nm in enumerate(FAMILIES))
        sse_soft += np.sum((blend - t[sl]) ** 2)
    print('soft-routed pooled                   %8.4f' % float(np.sqrt(sse_soft / ntot)))

    # ---- GATED-RESIDUAL router (the safe, high-EV design) -----------------
    # Start from the honest global NNLS blend of {dip,tl} (the GR family) and,
    # per well, nudge toward a robust structural anchor by a learned gate g in
    # [0,1].  g->0 recovers the blend, so this CANNOT do worse than the blend on
    # a well it correctly leaves alone; it only banks the oracle gap on wells it
    # confidently flags.  g* target is the per-well closed-form optimum; a LGBM
    # regressor predicts g from OBSERVABLE features under KFold; inference uses
    # no truth.
    from scipy.optimize import nnls
    print('\n=== GATED-RESIDUAL router (blend + learned nudge to grfree) ===')
    # global GR-family blend (OOF via KFold over wells), row-order = P/t order
    A = np.column_stack([P['dip'], P['tl']])
    blend_oof = np.full(len(t), np.nan)
    # build a per-well index array in current (sorted) order
    well_of_row = np.empty(len(t), dtype=int)
    for i in range(len(wids)):
        well_of_row[bnd[i]:bnd[i + 1]] = i
    for tr_w, te_w in kf.split(np.arange(len(wids))):
        tr_rows = np.isin(well_of_row, tr_w)
        te_rows = np.isin(well_of_row, te_w)
        wt, _ = nnls(A[tr_rows], t[tr_rows])
        blend_oof[te_rows] = A[te_rows] @ wt
    for anchor_name in ('grfree_line', 'grfree_med', 'grfree_surf'):
        anchor = P[anchor_name]
        # per-well optimal gate g* (closed form), clipped to [0,1]
        gstar = np.zeros(len(wids));
        for i in range(len(wids)):
            sl = slice(bnd[i], bnd[i + 1])
            a = anchor[sl] - blend_oof[sl]; r = t[sl] - blend_oof[sl]
            den = float(np.dot(a, a))
            gstar[i] = float(np.clip(np.dot(a, r) / den, 0.0, 1.0)) if den > 1e-9 else 0.0
        # learn g from observable features under KFold
        ghat = np.zeros(len(wids))
        for tr, te in kf.split(X):
            reg = lgb.LGBMRegressor(n_estimators=400, num_leaves=31, learning_rate=0.03,
                                    subsample=0.8, colsample_bytree=0.8, min_child_samples=10,
                                    verbose=-1)
            reg.fit(X[tr], gstar[tr])
            ghat[te] = reg.predict(X[te])
        ghat = np.clip(ghat, 0.0, 1.0)
        sse_g = 0.0; sse_orc = 0.0
        for i in range(len(wids)):
            sl = slice(bnd[i], bnd[i + 1])
            pr = (1 - ghat[i]) * blend_oof[sl] + ghat[i] * anchor[sl]
            sse_g += np.sum((pr - t[sl]) ** 2)
            po = (1 - gstar[i]) * blend_oof[sl] + gstar[i] * anchor[sl]
            sse_orc += np.sum((po - t[sl]) ** 2)
        base_blend = float(np.sqrt(np.sum((blend_oof - t) ** 2) / ntot))
        print('  anchor=%-11s  dip/tl-blend %.4f -> gated %.4f   (gate-oracle %.4f)  n_wells_gated=%d'
              % (anchor_name, base_blend, float(np.sqrt(sse_g / ntot)),
                 float(np.sqrt(sse_orc / ntot)), int((ghat > 0.05).sum())))


if __name__ == '__main__':
    main()
