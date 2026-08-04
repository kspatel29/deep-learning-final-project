"""Faithful reproduction of the public ~7-LB "ROGII Dual-Track Prefix-Calibrated
Geosteering" notebook, ported to run on OUR cross-validation.

Core per-well components (all self-contained: use only a well's OWN visible heel
+ its OWN typewell, so no cross-well training / no fold leakage):
  1. Selector T^S : likelihood-weighted particle-filter ensemble over GR scales
     + 14-config beam search, blended by a well-code-selected variant.
  2. Structural projection T^P on U = TVT + Z (robust deg-4 poly of dU vs norm MD).
  3. Anchor T^A = 0.30*(residual branch) + 0.70*T^S ; projection applied to T^A.

All PF/beam/selector/projection functions are copied VERBATIM from the notebook
(nb_source.txt CODE 11, 12, 30) with only import plumbing changed.

Leakage: never uses the target well's TVT, TVT (suffix), or formation tops. The
selector reads only TVT_input (the given visible heel) + the typewell log.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# ----------------------------------------------------------------------------
# Config constants (from notebook CODE 6 / 11) -- production profile
# ----------------------------------------------------------------------------
SP45_RIDGE_MODEL_WEIGHT = 0.30
SP45_SELECTOR_WEIGHT = 0.70
SP45_PROJECTION_DEGREE = 4
SP45_PROJECTION_BLEND_WEIGHT = 0.75
SP45_SELECTOR_N_PARTICLES = 500
SP45_SELECTOR_N_SEEDS = 128

SELECTOR_N_EVAL_THRESHOLD = 4840.0
SELECTOR_Z_SPAN_THRESHOLDS = (136.73000000000016, 185.5133333333342)
SELECTOR_BIN_VARIANTS = {
    0: 'pf_scale_5_hold_0.2',
    1: 'pf_scale_3_hold_0.15',
    2: 'pf_scale_12_beam_0.2_hold_0.15',
    3: 'pf_scale_5_hold_0.15',
    4: 'pf_scale_5_beam_0.05_hold_0.05',
    5: 'pf_scale_12_beam_0.2_hold_0.05',
}
SELECTOR_GLOBAL_VARIANT = 'pf_scale_8_hold_0.2'
SELECTOR_SCALES = (3.0, 5.0, 8.0, 12.0)

BEAM_CONFIGS = [
    (10, 20.0, 144.0, 2), (10, 8.0, 64.0, 2), (8, 35.0, 220.0, 1),
    (10, 14.0, 90.0, 5), (20, 4.0, 36.0, 3), (12, 12.0, 100.0, 3),
    (15, 25.0, 180.0, 2), (20, 30.0, 200.0, 2), (15, 10.0, 80.0, 4),
    (25, 6.0, 50.0, 3), (10, 40.0, 300.0, 1), (12, 18.0, 120.0, 5),
    (30, 8.0, 70.0, 2), (10, 50.0, 400.0, 0),
]

# residual "pp" controls (CODE 16)
RIDGE_PP_ALPHA = 1.0
RIDGE_PP_TAU = 85.0
RIDGE_PP_W_PF = 0.15


# ----------------------------------------------------------------------------
# Particle filter  (notebook CODE 11 -- verbatim)
# ----------------------------------------------------------------------------
def run_particle_filter(hw, tw, n_particles=500, seed=42,
                        init_tvt=None, init_rate=None, rate_mean=0.0,
                        surf_u=None, surf_alpha=0.0, surf_sigma=20.0):
    """Particle filter over U = TVT + Z.

    HYPOTHESIS KNOBS (all default to the ORIGINAL behaviour, bit-for-bit):
      init_tvt  : TVT anchor to start from. None -> last known heel TVT
                  (the original, and the physically-correct value: TVT is
                  continuous in MD, so TVT at the PS *is* observed).
      init_rate : initial dU/dMD of the particles. None -> `ir`, the dip
                  measured over the last 30 heel stations (original).
      surf_u    : (len(ev),) predicted U = TVT+Z from the NEIGHBOUR-kriged
                  marker surface along this well's KNOWN trajectory, datum-
                  calibrated on the well's OWN visible heel.  None -> off.
                  NEVER the target well's own markers/TVT (those ARE the label).
      surf_alpha: mixing weight of the surface observation term against the GR
                  term, in units of log-lik.  0.0 -> OFF and BIT-EXACT.
      surf_sigma: ft scale of the surface term (degenerate with surf_alpha:
                  only surf_alpha/surf_sigma**2 matters -- sweep surf_alpha).

      rate_mean : the value the AR(1) rate process mean-reverts TO.
                  0.0 -> original.  NOTE: the original therefore imposes a
                  prior that the structural dip decays to ZERO with a 500-step
                  time constant (MOM=0.998), while real suffix dip is a
                  SUSTAINED ~0.02-0.05. Setting rate_mean=r sustains dip r.
    """
    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)

    kn = hw[hw['TVT_input'].notna()]
    ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        return hw['TVT_input'].values.astype(float).copy(), 0.0

    last = kn.iloc[-1]
    last_tvt = float(last['TVT_input'])
    last_Z = float(last['Z'])
    last_MD = float(last['MD'])

    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))

    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values)
    dz = np.diff(tail['Z'].values)
    dm = np.diff(tail['MD'].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0

    N = n_particles
    rng = np.random.default_rng(seed)
    ls = (last_tvt if init_tvt is None else float(init_tvt)) + last_Z
    pos = ls + 4.5 * rng.standard_normal(N)
    rate = (ir if init_rate is None else float(init_rate)) + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N

    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5

    md_v = ev['MD'].values.astype(float)
    z_v = ev['Z'].values.astype(float)
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]

    out_vals = hw['TVT_input'].values.astype(float).copy()
    res = np.empty(len(ev))
    prev_MD = last_MD
    log_lik = 0.0

    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = rate_mean + MOM * (rate - rate_mean) + VN * rng.standard_normal(N)
        pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = pos - z_v[i]
        tvt_p = np.clip(tvt_p, tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos = tvt_p + z_v[i]

        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d**2, 600.))
        lk = np.maximum(lk, 1e-300)
        # --- surface (structural) observation term ---------------------------
        # Bayesian fusion: p(obs|particle) = p(GR|particle) * p(surface|particle)^alpha.
        # Consumes NO rng, so surf_alpha=0.0 (default) is bit-for-bit the original.
        if surf_u is not None and surf_alpha > 0.0:
            su = surf_u[i]
            if np.isfinite(su):
                dsx = (pos - su) / surf_sigma
                lk = lk * np.exp(-0.5 * surf_alpha * np.minimum(dsx**2, 600.))
                lk = np.maximum(lk, 1e-300)
        avg_lk = float((w * lk).sum())
        log_lik += np.log(max(avg_lk, 1e-300))
        w = w * lk
        ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N

        n_eff = 1.0 / (w**2).sum()
        if n_eff < RESAMP * N:
            cum = np.cumsum(w)
            u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N

        res[i] = float(np.dot(w, pos - z_v[i]))
        prev_MD = md_v[i]

    out_vals[list(ev.index)] = res
    return out_vals, log_lik


def run_pf_seeds(hw, tw, n_particles=500, n_seeds=128, **pf_kw):
    """Run the PF once per seed and return the RAW per-seed candidate pool.

    Returns (pred_arr, liks) with pred_arr shape (n_seeds, n_rows) and liks
    shape (n_seeds,).  This is exactly the loop that
    run_pf_lik_ensemble_scales() used to perform inline; it is factored out so
    diagnostics can inspect the individual seed hypotheses before they are
    collapsed by the likelihood-weighted average.
    """
    preds = []
    liks = []
    for s in range(n_seeds):
        p, ll = run_particle_filter(hw, tw, n_particles=n_particles, seed=s, **pf_kw)
        preds.append(p)
        liks.append(ll)
    return np.stack(preds, 0), np.array(liks)


def blend_pf_seeds(pred_arr, liks, scales=SELECTOR_SCALES):
    """Likelihood-weighted blend of a seed pool -> {f'pf_scale_{s:g}': pred}."""
    liks_n = liks - liks.max()
    out = {}
    for scale in scales:
        weights = np.exp(liks_n / float(scale))
        weights /= weights.sum()
        out[f'pf_scale_{scale:g}'] = (weights[:, None] * pred_arr).sum(0)
    out['pf_mean'] = pred_arr.mean(0)
    return out


def run_pf_lik_ensemble_scales(hw, tw, scales=SELECTOR_SCALES, n_particles=500, n_seeds=128):
    pred_arr, liks = run_pf_seeds(hw, tw, n_particles=n_particles, n_seeds=n_seeds)
    liks_n = liks - liks.max()
    out = {}
    for scale in scales:
        weights = np.exp(liks_n / float(scale))
        weights /= weights.sum()
        out[f'pf_scale_{scale:g}'] = (weights[:, None] * pred_arr).sum(0)
    out['pf_mean'] = pred_arr.mean(0)
    return out


# ----------------------------------------------------------------------------
# Beam search (notebook CODE 11 -- verbatim)
# ----------------------------------------------------------------------------
def beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs=10, mc=20.0, es=144.0, r=2):
    n = len(hgr); nt = len(tw_tvt)
    if n == 0:
        return np.array([last_tvt])
    if r > 0 and n > max(3, 2 * r + 1):
        win = min(2 * r + 1, n if n % 2 == 1 else n - 1)
        sgr = savgol_filter(hgr, win, min(2, win - 1))
    else:
        sgr = hgr.copy()
    si = int(np.argmin(np.abs(tw_tvt - last_tvt)))
    MOVES = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
    MC = mc * np.array([2., 1., 0., 1., 2.])
    bidx = np.full(bs, si, dtype=np.int64)
    bcost = np.full(bs, np.inf); bcost[0] = 0.
    bn = 1
    result = np.zeros(n)
    for step in range(n):
        gv = sgr[step]
        ni = bidx[:bn, None] + MOVES[None, :]
        ci = np.clip(ni, 0, nt - 1)
        valid = (ni >= 0) & (ni < nt)
        gr_e = (gv - tw_gr[ci])**2 / es
        tot = bcost[:bn, None] + gr_e + MC[None, :]
        tot = np.where(valid, tot, np.inf)
        ni_f = ni.flatten(); tot_f = tot.flatten(); vf = valid.flatten()
        ni_f = ni_f[vf]; tot_f = tot_f[vf]
        order = np.argsort(tot_f)
        ni_s = ni_f[order]; tot_s = tot_f[order]
        _, first = np.unique(ni_s, return_index=True)
        ni_u = ni_s[first]; tot_u = tot_s[first]
        kept = min(bs, len(ni_u))
        top = np.argpartition(tot_u, min(kept - 1, len(tot_u) - 1))[:kept]
        top = top[np.argsort(tot_u[top])]
        bidx[:kept] = ni_u[top]; bcost[:kept] = tot_u[top]
        if kept < bs:
            bidx[kept:] = bidx[kept - 1]; bcost[kept:] = np.inf
        bn = kept
        result[step] = tw_tvt[bidx[0]]
    return result


def run_beam_ensemble(hw, tw):
    kn = hw[hw['TVT_input'].notna()]
    ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        return hw['TVT_input'].values.astype(float).copy()
    last_tvt = float(kn.iloc[-1]['TVT_input'])
    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)
    gr_all = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)
    hgr = gr_all[ev.index]
    beam_results = [beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs, mc, es, r)
                    for (bs, mc, es, r) in BEAM_CONFIGS]
    beam_mean = np.stack(beam_results, 0).mean(0)
    out = hw['TVT_input'].values.astype(float).copy()
    out[list(ev.index)] = beam_mean
    return out


# ----------------------------------------------------------------------------
# Selector variant logic (notebook CODE 11/12 -- verbatim, bimodal OFF)
# ----------------------------------------------------------------------------
def selector_well_code(hw):
    eval_mask = hw['TVT_input'].isna().to_numpy()
    n_eval = float(eval_mask.sum())
    z_eval = hw.loc[eval_mask, 'Z'].values.astype(float)
    z_span = float(np.nanmax(z_eval) - np.nanmin(z_eval)) if len(z_eval) else 0.0
    n_bin = int(n_eval > SELECTOR_N_EVAL_THRESHOLD)
    z_bin = int(np.searchsorted(SELECTOR_Z_SPAN_THRESHOLDS, z_span, side='right'))
    code = n_bin + 2 * z_bin
    variant = SELECTOR_BIN_VARIANTS.get(code, SELECTOR_GLOBAL_VARIANT)
    return code, variant, n_eval, z_span


def parse_selector_variant(name):
    parts = name.split('_')
    scale = float(parts[2])
    beam_weight = 0.0; hold_weight = 0.0
    if 'beam' in parts:
        beam_weight = float(parts[parts.index('beam') + 1])
    if 'hold' in parts:
        hold_weight = float(parts[parts.index('hold') + 1])
    return scale, beam_weight, hold_weight


def apply_selector_variant(name, pf_by_scale, tvt_beam, last_known_tvt, hw=None, tw=None):
    # production path: RUN_BIMODAL_DETECTOR = False
    scale, beam_weight, hold_weight = parse_selector_variant(name)
    base = pf_by_scale.get(f'pf_scale_{scale:g}')
    if base is None:
        base = pf_by_scale['pf_scale_8']
    base = np.asarray(base, dtype=float)
    tvt_beam = np.asarray(tvt_beam, dtype=float)
    pred = (1.0 - beam_weight) * base + beam_weight * tvt_beam
    pred = (1.0 - hold_weight) * pred + hold_weight * last_known_tvt
    return pred


# ----------------------------------------------------------------------------
# Structural projection on U = TVT + Z  (notebook CODE 30 -- verbatim _robfit)
# ----------------------------------------------------------------------------
def _robfit(s, y, deg=5):
    if len(s) < deg + 2:
        return y.copy()
    c = np.polyfit(s, y, deg)
    for _ in range(4):
        r = y - np.polyval(c, s)
        sc = np.median(np.abs(r)) * 1.4826 + 1e-6
        c = np.polyfit(s, y, deg, w=1.0 / (1.0 + (r / (2.0 * sc)) ** 2))
    return np.polyval(c, s)


def apply_projection(hw, ev_idx, tvt_anchor_ev):
    """Project the anchor trajectory over the suffix (eval rows).
    hw: horizontal df with MD, Z, TVT_input. ev_idx: positional eval indices.
    tvt_anchor_ev: anchor TVT at eval rows.  Returns projected TVT at eval rows.
    Verbatim math from CODE 30."""
    kn = hw[hw['TVT_input'].notna()]
    if len(kn) < 5:
        return tvt_anchor_ev
    last = kn.iloc[-1]
    anchor = float(last['TVT_input']) + float(last['Z'])
    ps = float(last['MD']); end = float(hw['MD'].iloc[-1])
    Z = hw['Z'].values[ev_idx].astype(float)
    md = hw['MD'].values[ev_idx].astype(float)
    s = (md - ps) / max(end - ps, 1e-6)
    tvt = np.asarray(tvt_anchor_ev, dtype=float)
    fit = _robfit(s, (tvt + Z) - anchor, int(SP45_PROJECTION_DEGREE))
    tvt_fit_full = (anchor + fit) - Z
    tvt_fit = (1.0 - SP45_PROJECTION_BLEND_WEIGHT) * tvt + SP45_PROJECTION_BLEND_WEIGHT * tvt_fit_full
    if not np.all(np.isfinite(tvt_fit)):
        return tvt_anchor_ev
    return tvt_fit


# ----------------------------------------------------------------------------
# Residual "pp" branch (notebook CODE 22) -- used for the 0.30 anchor weight.
# apply_pp blends a model-residual (md) with the PF-residual (pd_) via a warm-up.
# ----------------------------------------------------------------------------
def apply_pp(md_since_ev, model_resid, pf_resid, alpha, tau, w_pf):
    d = model_resid * (1 - w_pf) + pf_resid * w_pf
    if tau:
        d = d * (1. - np.exp(-np.maximum(md_since_ev, 0.) / tau))
    return d * alpha
