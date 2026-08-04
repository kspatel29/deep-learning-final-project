"""Faithful reproduction of the ~7-LB notebook's PREFIX-VERIFIED ("gold") branch
selection, ported to OUR cross-validation. Fixes the wrong-GR-branch tail of the
PF selector by validating candidate trajectories on the VISIBLE HEEL only.

Ported VERBATIM from nb_source.txt CODE block at lines 3966-4544:
  _gold_robust_poly_predict, _gold_poly_candidates, _gold_variant_grid,
  _gold_pf_candidates, _gold_default_pf_name, _gold_calibrate_well, _gold_alpha,
  and the per-well bounded-move apply (from _gold_profile_output).

LEAKAGE / faithfulness note:
  The notebook's candidate pool also contains surface_* / dense_* / contact_*
  generators built from FORMATION TOPS and cross-well surface imputers. Those are
  excluded here: the task forbids formation tops, and cross-well imputers would be
  fold leakage in our CV. The retained pool (poly-U geometric extrapolations + PF
  selector variants) is fully self-contained: each candidate uses only the well's
  OWN visible heel (TVT_input) + MD/X/Y/Z/GR + its OWN typewell. No suffix truth,
  no formation tops. The heel cut-validation masks only the KNOWN heel tail and
  scores against known heel values -> no truth leakage.
"""
from __future__ import annotations
import numpy as np
from tvt import rogii_repro as R

# ---- profiles (verbatim from nb CODE, _GOLD_PROFILES) ----------------------
GOLD_PROFILES = {
    'conservative': dict(min_gain=1.00, max_best=9.0, min_consistency=0.67, base=0.06,
                         gain_scale=0.12, margin_scale=0.04, quality_bonus=0.02, cap=0.22,
                         clip_base=8.0, clip_gain=3.0, clip_max=18.0, delta_soft=22.0, p95_hard=55.0),
    'balanced':     dict(min_gain=0.55, max_best=12.0, min_consistency=0.50, base=0.08,
                         gain_scale=0.20, margin_scale=0.06, quality_bonus=0.04, cap=0.40,
                         clip_base=10.0, clip_gain=4.5, clip_max=30.0, delta_soft=30.0, p95_hard=75.0),
    'aggressive':   dict(min_gain=0.25, max_best=15.0, min_consistency=0.34, base=0.12,
                         gain_scale=0.32, margin_scale=0.10, quality_bonus=0.06, cap=0.56,
                         clip_base=14.0, clip_gain=7.0, clip_max=45.0, delta_soft=42.0, p95_hard=110.0),
}

GOLD_CUT_FRACS = (0.50, 0.65, 0.75)


def _gold_rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) == 0:
        return float('nan')
    d = a[m] - b[m]
    return float(np.sqrt(np.mean(d * d)))


def _gold_robust_poly_predict(x_known, y_known, x_all, deg):
    x_known = np.asarray(x_known, float); y_known = np.asarray(y_known, float); x_all = np.asarray(x_all, float)
    m = np.isfinite(x_known) & np.isfinite(y_known)
    x_known = x_known[m]; y_known = y_known[m]
    if len(x_known) < 3:
        fill = float(np.nanmedian(y_known)) if len(y_known) else 0.0
        return np.full_like(x_all, fill, dtype=float)
    deg = int(min(max(1, deg), len(x_known) - 1))
    x0 = float(x_known[0])
    xs = float(np.nanmax(x_known) - np.nanmin(x_known))
    if (not np.isfinite(xs)) or xs < 1e-6:
        xs = 1.0
    xk = (x_known - x0) / xs; xa = (x_all - x0) / xs
    try:
        coef = np.polyfit(xk, y_known, deg)
        for _ in range(5):
            fit = np.polyval(coef, xk); res = y_known - fit
            sc = 1.4826 * float(np.nanmedian(np.abs(res - np.nanmedian(res)))) + 1e-6
            weights = 1.0 / (1.0 + (res / (2.5 * sc)) ** 2)
            coef = np.polyfit(xk, y_known, deg, w=weights)
        return np.polyval(coef, xa).astype(float)
    except Exception:
        return np.full_like(x_all, float(np.nanmedian(y_known)), dtype=float)


def _gold_poly_candidates(hw_masked):
    out = {}
    tvt = hw_masked['TVT_input'].to_numpy(float)
    md = hw_masked['MD'].to_numpy(float)
    z = hw_masked['Z'].to_numpy(float)
    kn = np.flatnonzero(np.isfinite(tvt) & np.isfinite(md) & np.isfinite(z))
    if len(kn) < 30:
        return out
    u = tvt + z
    for tail in (80, 160, 320, 640, 1000000):
        sel = kn[-min(int(tail), len(kn)):]
        if len(sel) < 30:
            continue
        tag = 'all' if tail >= 1000000 else f'tail{tail}'
        for deg in (1, 2, 3):
            if len(sel) < deg + 12:
                continue
            uhat = _gold_robust_poly_predict(md[sel], u[sel], md, deg)
            out[f'poly_u_deg{deg}_{tag}'] = (uhat - z).astype(float)
    return out


def _gold_variant_grid():
    variants = set()
    try:
        variants.update(R.SELECTOR_BIN_VARIANTS.values())
        variants.add(R.SELECTOR_GLOBAL_VARIANT)
    except Exception:
        pass
    for scale in (3, 5, 8, 12):
        for hold in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
            variants.add(f'pf_scale_{scale:g}_hold_{hold:g}')
        for beam in (0.05, 0.10, 0.20, 0.30):
            for hold in (0.0, 0.05, 0.10, 0.15, 0.20):
                variants.add(f'pf_scale_{scale:g}_beam_{beam:g}_hold_{hold:g}')
    return sorted(variants)


def _gold_pf_candidates(hw_masked, tw, variants, n_seeds, n_particles):
    out = {}
    kn = hw_masked[hw_masked['TVT_input'].notna()]
    ev = hw_masked[hw_masked['TVT_input'].isna()]
    if len(kn) < 30 or len(ev) == 0:
        return out
    try:
        pf_by_scale = R.run_pf_lik_ensemble_scales(
            hw_masked, tw, scales=R.SELECTOR_SCALES,
            n_particles=int(n_particles), n_seeds=int(n_seeds))
        try:
            tvt_beam = R.run_beam_ensemble(hw_masked, tw)
        except Exception:
            tvt_beam = pf_by_scale.get('pf_mean')
            if tvt_beam is None:
                tvt_beam = next(iter(pf_by_scale.values()))
        last_known_tvt = float(kn['TVT_input'].iloc[-1])
        for variant in variants:
            try:
                pred = R.apply_selector_variant(variant, pf_by_scale, tvt_beam, last_known_tvt, hw=hw_masked, tw=tw)
                if pred is not None and len(pred) == len(hw_masked):
                    out['pf|' + variant] = np.asarray(pred, float)
            except Exception:
                pass
    except Exception as e:
        print('PF calibration skipped:', e)
    return out


def _gold_candidate_pool(hw_masked, tw, variants, include_pf=True, n_seeds=24, n_particles=350):
    pool = {}
    pool.update(_gold_poly_candidates(hw_masked))
    if include_pf:
        pool.update(_gold_pf_candidates(hw_masked, tw, variants, n_seeds=n_seeds, n_particles=n_particles))
    clean = {}
    for name, pred in pool.items():
        arr = np.asarray(pred, float)
        if len(arr) == len(hw_masked) and np.isfinite(arr).sum() >= max(20, len(hw_masked) // 20):
            clean[name] = arr
    return clean


def _gold_default_pf_name(hw):
    try:
        return 'pf|' + R.selector_well_code(hw)[1]
    except Exception:
        try:
            return 'pf|' + R.SELECTOR_GLOBAL_VARIANT
        except Exception:
            return None


def gold_calibrate_well(hw, tw, variants, cut_fracs=GOLD_CUT_FRACS,
                        cal_seeds=24, particles=350, include_pf=True):
    """Heel cut-validation. hw must be reset_index(drop=True) with TVT_input NaN on
    the hidden suffix and finite on the visible heel. Returns a report dict."""
    tvt = hw['TVT_input'].to_numpy(float)
    is_known = np.isfinite(tvt); is_hidden = ~is_known
    if not bool(is_hidden.any()):
        return None
    first_hidden = int(np.flatnonzero(is_hidden)[0])
    known_prefix = np.flatnonzero(is_known & (np.arange(len(hw)) < first_hidden))
    if len(known_prefix) < 140:
        return dict(status='skip_short_prefix', known_prefix=int(len(known_prefix)))
    cuts = []
    for frac in cut_fracs:
        cut_pos = int(round(len(known_prefix) * float(frac)))
        cut_pos = max(50, min(cut_pos, len(known_prefix) - 35))
        if cut_pos <= 0 or cut_pos >= len(known_prefix):
            continue
        cutoff_idx = int(known_prefix[cut_pos - 1])
        hold_idx = known_prefix[cut_pos:]
        if len(hold_idx) >= 35:
            cuts.append((float(frac), cutoff_idx, hold_idx))
    if not cuts:
        return dict(status='skip_no_holdout', known_prefix=int(len(known_prefix)))
    scores = {}; cut_rows = []
    default_name = _gold_default_pf_name(hw)
    for frac, cutoff_idx, hold_idx in cuts:
        hw_m = hw.copy(deep=True)
        hw_m.loc[hw_m.index > cutoff_idx, 'TVT_input'] = np.nan
        pool = _gold_candidate_pool(hw_m, tw, variants, include_pf=include_pf,
                                    n_seeds=cal_seeds, n_particles=particles)
        y = tvt[hold_idx]
        row = {'cut_frac': frac, 'holdout_rows': int(len(hold_idx)), 'candidates': int(len(pool))}
        local = []
        for name, pred in pool.items():
            err = _gold_rmse(pred[hold_idx], y)
            if np.isfinite(err):
                scores.setdefault(name, []).append(err); local.append((err, name))
        local.sort()
        if local:
            row['best_name'] = local[0][1]; row['best_rmse'] = float(local[0][0])
            row['default_rmse'] = float(_gold_rmse(pool[default_name][hold_idx], y)) if default_name in pool else float('nan')
        cut_rows.append(row)
    if not scores:
        return dict(status='skip_no_scores', known_prefix=int(len(known_prefix)))
    agg = {}
    for name, vals in scores.items():
        vals = np.asarray(vals, float)
        agg[name] = float(np.nanmedian(vals) + 0.10 * np.nanstd(vals))
    ordered = sorted((v, k) for k, v in agg.items() if np.isfinite(v))
    if not ordered:
        return dict(status='skip_nonfinite_scores', known_prefix=int(len(known_prefix)))
    best_score, best_name = ordered[0]
    second_score = ordered[1][0] if len(ordered) > 1 else best_score
    if default_name is not None and default_name in agg:
        default_score = float(agg[default_name])
    else:
        pf_scores = [v for k, v in agg.items() if k.startswith('pf|')]
        default_score = float(np.nanmedian(pf_scores)) if pf_scores else float(second_score)
    consistency = 0.0; comparable = 0
    for row in cut_rows:
        if np.isfinite(row.get('default_rmse', np.nan)):
            comparable += 1
            if row.get('best_rmse', float('inf')) <= row['default_rmse'] - 0.25:
                consistency += 1.0
    if comparable:
        consistency /= comparable
    else:
        winners = [r.get('best_name') for r in cut_rows if r.get('best_name')]
        consistency = float(sum(w == best_name for w in winners)) / max(1, len(winners))
    return dict(status='ok', known_prefix=int(len(known_prefix)), cuts=int(len(cut_rows)),
                candidate_count=int(len(agg)), best_name=best_name, best_score=float(best_score),
                second_score=float(second_score), default_name=default_name,
                default_score=float(default_score), gain=float(default_score - best_score),
                rank_margin=float(second_score - best_score), consistency=float(consistency))


def gold_alpha(report, delta_rmse, delta_p95, profile_name):
    p = GOLD_PROFILES[profile_name]
    if report.get('status') != 'ok':
        return 0.0
    gain = float(report.get('gain', 0.0)); best = float(report.get('best_score', float('inf')))
    margin = float(report.get('rank_margin', 0.0)); consistency = float(report.get('consistency', 0.0))
    if (not np.isfinite(best)) or best > p['max_best'] or gain < p['min_gain'] or consistency < p['min_consistency']:
        return 0.0
    alpha = p['base']
    alpha += p['gain_scale'] * min(max(gain, 0.0), 5.0) / 5.0
    alpha += p['margin_scale'] * min(max(margin, 0.0), 3.0) / 3.0
    if best <= 5.0:
        alpha += p['quality_bonus']
    best_name = str(report.get('best_name', ''))
    if (best_name.startswith('surface_') or best_name.startswith('dense_') or best_name.startswith('poly_') or best_name.startswith('contact_')) and consistency >= 0.67:
        alpha += 0.03 if profile_name != 'aggressive' else 0.06
    if np.isfinite(delta_rmse) and delta_rmse > p['delta_soft']:
        alpha *= max(0.20, p['delta_soft'] / max(delta_rmse, 1e-6))
    if np.isfinite(delta_p95) and delta_p95 > p['p95_hard']:
        return 0.0
    return float(min(p['cap'], max(0.0, alpha)))


def gold_apply_move(base_ev, cand_ev, report, profile_name):
    """Faithful per-well bounded move (from _gold_profile_output). base/cand over
    suffix rows in order. Returns (moved_ev, alpha, max_move)."""
    base = np.asarray(base_ev, float); cand = np.asarray(cand_ev, float)
    ok = np.isfinite(cand) & np.isfinite(base)
    if int(ok.sum()) != len(base):
        return base.copy(), 0.0, 0.0
    diff = cand - base
    delta_rmse = float(np.sqrt(np.mean(diff * diff))) if len(diff) else float('nan')
    delta_p95 = float(np.quantile(np.abs(diff), 0.95)) if len(diff) else float('nan')
    alpha = gold_alpha(report, delta_rmse, delta_p95, profile_name)
    prof = GOLD_PROFILES[profile_name]
    gain = max(0.0, float(report.get('gain', 0.0)))
    max_move = min(prof['clip_max'], prof['clip_base'] + prof['clip_gain'] * np.sqrt(gain + 1e-9))
    ramp = 1.0 - np.exp(-np.arange(len(diff), dtype=float) / max(80.0, 0.12 * max(1, len(diff))))
    move = np.clip(alpha * ramp * diff, -max_move, max_move)
    return base + move, float(alpha), float(max_move)
