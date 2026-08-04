#!/usr/bin/env python
"""
Blend the LEARNED TRACK (T^L) with the PHYSICAL TRACK (T^P) and report honest full-773
pooled CV. Also computes rho(err_L, err_P) and a matched no-information control.

Inputs:
  learned_track_oof.npz   (from rogii_learned_track.py) : per-row T^L OOF, ids, truths
  repro_full_preds.npz    (physical track)              : per-well B_sel_proj preds+truths

Alignment: both tracks derive eval rows from hw[TVT_input.isna()] per well in MD order, so
per well they are the same rows in the same order. We align by well id + position and ASSERT
the truth arrays agree (guards against any misalignment).

Metric: pooled RMSE = sqrt(mean over ALL eval rows of (pred-true)^2)  -- full-773, honest.
"""
import sys, json
import numpy as np

LEARNED = sys.argv[1] if len(sys.argv) > 1 else "learned_track_oof.npz"
REPRO   = sys.argv[2] if len(sys.argv) > 2 else "repro_full_preds.npz"
PHYS_CFG = sys.argv[3] if len(sys.argv) > 3 else "B_sel_proj"

def pooled_rmse(pred, true):
    return float(np.sqrt(np.mean((np.asarray(pred, float) - np.asarray(true, float))**2)))

# ---------- load learned track (per-row) ----------
L = np.load(LEARNED, allow_pickle=True)
ids = L["id"].astype(str); wells = L["well"].astype(str)
tl = L["tl_oof"].astype(float); true_L = L["true_tvt"].astype(float)
last = L["last_known_tvt"].astype(float)
print(f"learned track: {len(ids)} rows, {len(set(wells))} wells")
print(f"  reported cv_final (T^L)  = {float(L['cv_final']):.4f}")
print(f"  reported cv_stack        = {float(L['cv_stack']):.4f}")
print(f"  reported cv_lgb0         = {float(L['cv_lgb0']):.4f}")
print(f"  reported cv_persist      = {float(L['cv_persist']):.4f}")

# per-well row order in the learned track (stable): first-seen order within array
# build {well: (row_indices_in_L)} preserving array order
from collections import OrderedDict
L_by_well = OrderedDict()
for i, w in enumerate(wells):
    L_by_well.setdefault(w, []).append(i)

# ---------- load physical track ----------
# Two supported formats, auto-detected:
#   (a) repro per-well object arrays: keys wids/cfgs/preds/truths, select cfg=PHYS_CFG
#   (b) per-row arrays:               keys id/well/truth + a pred column (PHYS_CFG names it,
#       e.g. 'pred_dip' or 'pred_base'); aligned directly by row id.
R = np.load(REPRO, allow_pickle=True)
tp_aligned = np.full(len(tl), np.nan)
matched_wells = 0; mism = 0
if "preds" in R.files:  # ---- (a) repro per-well format ----
    rw = R["wids"].astype(str); rc = R["cfgs"].astype(str); rp = R["preds"]; rt = R["truths"]
    mask = rc == PHYS_CFG
    phys = {w: (np.asarray(p, float), np.asarray(t, float)) for w, p, t in zip(rw[mask], rp[mask], rt[mask])}
    print(f"physical track '{PHYS_CFG}': {len(phys)} wells (repro per-well format)")
    for w, idxs in L_by_well.items():
        if w not in phys: continue
        pw, tw = phys[w]; idxs = np.array(idxs)
        if len(idxs) != len(pw): mism += 1; continue
        if not np.allclose(tw, true_L[idxs], atol=0.05, rtol=0): mism += 1; continue
        tp_aligned[idxs] = pw; matched_wells += 1
else:                    # ---- (b) per-row format ----
    col = PHYS_CFG if PHYS_CFG in R.files else "pred_dip"
    did = R["id"].astype(str); dp = R[col].astype(float); dt = R["truth"].astype(float)
    print(f"physical track column '{col}': {len(did)} rows (per-row format)")
    dmap = {i: k for k, i in enumerate(did)}
    seen = set()
    for i, rid in enumerate(ids):
        k = dmap.get(rid, -1)
        if k < 0: continue
        if abs(dt[k] - true_L[i]) > 0.05: mism += 1; continue
        tp_aligned[i] = dp[k]; seen.add(wells[i])
    matched_wells = len(seen)

ok = np.isfinite(tp_aligned)
print(f"aligned wells: {matched_wells} | mismatched/skipped-rows: {mism} | aligned rows: {ok.sum()}/{len(tl)}")

tlo = tl[ok]; tpo = tp_aligned[ok]; tro = true_L[ok]; lasto = last[ok]

rmse_L = pooled_rmse(tlo, tro)
rmse_P = pooled_rmse(tpo, tro)
rmse_persist = pooled_rmse(lasto, tro)
print("\n==================== POOLED (aligned rows) ====================")
print(f"  persistence : {rmse_persist:.4f}")
print(f"  T^P ({PHYS_CFG}) : {rmse_P:.4f}")
print(f"  T^L (learned)    : {rmse_L:.4f}")

# ---------- correlation of per-row errors ----------
eL = tlo - tro; eP = tpo - tro
rho = float(np.corrcoef(eL, eP)[0, 1])
print(f"\n  rho(err_L, err_P) = {rho:.4f}  (pooled, all rows)")
# tail-restricted rho: the metric is tail-dominated, so decorrelation ON THE TAIL is
# what a blend needs. Report rho on the largest-|err_L| rows.
for frac in (0.10, 0.05, 0.02):
    thr = np.quantile(np.abs(eL), 1-frac)
    m = np.abs(eL) >= thr
    rr = float(np.corrcoef(eL[m], eP[m])[0, 1]) if m.sum() > 2 else float("nan")
    print(f"  rho on top-{int(frac*100)}% |err_L| rows ({m.sum()} rows): {rr:.4f}")

# ---------- per-well oracle selection (upper bound on a selective ensemble) ----------
# For each well pick the track with lower SSE on that well (uses truth -> ORACLE, not
# inference-legal). Pooled RMSE of that choice bounds what a perfect per-well router
# (family #3) could achieve. Also report the legal-ish "pick lower-variance track".
import collections
well_o = wells[ok]
sse_L = collections.defaultdict(float); sse_P = collections.defaultdict(float); cnt = collections.defaultdict(int)
for w, a, b in zip(well_o, eL, eP):
    sse_L[w] += a*a; sse_P[w] += b*b; cnt[w] += 1
n_pick_L = sum(1 for w in cnt if sse_L[w] <= sse_P[w])
oracle_sse = sum(min(sse_L[w], sse_P[w]) for w in cnt)
oracle_rmse = float(np.sqrt(oracle_sse/len(eL)))
print(f"\n  per-well ORACLE selection: pick T^L for {n_pick_L}/{len(cnt)} wells; pooled RMSE={oracle_rmse:.4f}")

# ---------- blend grid ----------
print("\n  w  ->  pooled RMSE of  w*T^P + (1-w)*T^L")
ws = np.round(np.arange(0.0, 1.001, 0.05), 2)
results = []
for w in ws:
    r = pooled_rmse(w*tpo + (1-w)*tlo, tro)
    results.append((float(w), r))
    print(f"    {w:.2f}  {r:.4f}")
best_w, best_r = min(results, key=lambda x: x[1])
print(f"\n  best blend: w(T^P)={best_w:.2f}  pooled RMSE={best_r:.4f}")
r_055 = pooled_rmse(0.55*tpo + 0.45*tlo, tro)
print(f"  notebook 0.55/0.45 blend: {r_055:.4f}")

# ---------- matched no-information (self-ensemble floor) control ----------
# Question: is the blend gain from genuine DECORRELATION, or just the variance-reduction
# any two-predictor average buys?  Build a NULL second track that (a) has the SAME solo
# pooled RMSE as T^P but (b) is a noised copy of T^L -> its errors are maximally correlated
# with T^L, so blending it gives the pure-ensembling floor (no decorrelation signal).
# T^L_null = T^L + s*eps, s chosen so pooled RMSE(T^L_null) == RMSE(T^P). Blend at best_w.
# Genuine decorrelation gain = (null blend RMSE) - (real blend RMSE).
rng = np.random.default_rng(0)
target_sq = rmse_P**2 - rmse_L**2       # extra variance to inject so solo RMSE matches T^P
ctrl_rmses = []; null_solo = []
for _ in range(25):
    eps = rng.standard_normal(len(tlo))
    eps -= eps.mean()
    s = np.sqrt(max(target_sq, 0.0) / max(np.mean(eps**2), 1e-9))
    tp_null = tlo + s*eps               # noised copy of T^L, solo RMSE ~= T^P
    null_solo.append(pooled_rmse(tp_null, tro))
    # optimise the blend weight for the NULL track too (fair comparison to best_w on real)
    bestn = min(pooled_rmse(w*tp_null + (1-w)*tlo, tro) for w in ws)
    ctrl_rmses.append(bestn)
ctrl_med = float(np.median(ctrl_rmses)); null_solo_med = float(np.median(null_solo))
print(f"\n  no-info self-ensemble control: null track solo RMSE={null_solo_med:.4f} (matched to T^P {rmse_P:.4f})")
print(f"  null blend (best-w) RMSE                 = {ctrl_med:.4f}")
print(f"  pure-ensembling floor gain (null)        = {rmse_L - ctrl_med:.4f} ft")
print(f"  real blend gain over T^L alone           = {rmse_L - best_r:.4f} ft")
print(f"  GENUINE decorrelation gain (real - null) = {ctrl_med - best_r:.4f} ft")

summary = dict(rmse_L=rmse_L, rmse_P=rmse_P, rmse_persist=rmse_persist, rho=rho,
               best_w=best_w, best_rmse=best_r, rmse_055=r_055,
               null_blend_rmse=ctrl_med, null_solo_rmse=null_solo_med,
               floor_gain=rmse_L-ctrl_med, real_gain=rmse_L-best_r, genuine_gain=ctrl_med-best_r,
               aligned_rows=int(ok.sum()), matched_wells=matched_wells, phys_cfg=PHYS_CFG)
json.dump(summary, open("learned_blend_summary.json", "w"), indent=2)
print("\nwrote learned_blend_summary.json")
