#!/usr/bin/env python
"""TASK: GRADIENT-COUPLED (residual-space) PF vs the LEVEL-attraction fusion.

=== THE ALGEBRA, DERIVED BEFORE ANY CODE ===================================
`_surf_u` anchors the kriged surface on the well's own visible heel:

    c  = last_tvt - (ps_top - Z[ps]);   su = top + c
 => su_ps == ps_top + c == last_tvt + Z[ps] == ls == U(PS)      EXACTLY.

So the surface path passes THROUGH the observed U at the PS, the observed
residual at the PS is IDENTICALLY ZERO, and no c_w calibration exists anywhere
in this construction (it cancels structurally, as already established).

RESIDUAL FILTER (G1).  Track R = U - su(MD), rate rR = dR/dMD:
    rR_i = MOM*rR_{i-1} + VN*e                    (reverts to 0 IN RESIDUAL SPACE)
    R_i  = R_{i-1} + rR_i*dm_i + PN*e
    pos_i = R_i + su_i
Substituting pos_{i-1} = R_{i-1} + su_{i-1}:
    pos_i = pos_{i-1} + (rR_i + g_i)*dm_i + PN*e,   g_i := (su_i - su_{i-1})/dm_i
and with rate_i := rR_i + g_i,
    rate_i = g_i + MOM*(rate_{i-1} - g_{i-1}) + VN*e.               (*)

=> G1 IS ALGEBRAICALLY IDENTICAL to the U-space filter whose AR(1) rate target
   is the per-step surface gradient, PROVIDED the recursion is (*).  They are
   ONE estimator, not two hypotheses.  NOTE the brief's sketch
   `rate <- MOM*rate + (1-MOM)*g_i + VN*e` is a DIFFERENT and mis-specified
   recursion: it reverts to g with a 1/(1-MOM)=500-step LAG instead of tracking
   it, so it would still drift.  (*) is the correct nonzero-mean AR(1).
   G1 and G2 here differ ONLY in floating-point association order; any
   divergence is fp chaos amplified by resampling, NOT a mechanism difference.
   That is exactly what the G1/G2 gate below measures.

BETA: g <- beta*g is the coupling knob.  beta=0 => g==0 => (*) collapses to the
original `rate = MOM*rate + VN*e` => BIT-EXACT incumbent.  beta=1 => full
gradient coupling.  One knob spanning control -> G1.  No level term ever.

H (gradient smoothing scale): h=0 uses the EXACT per-step increment, for which
su_int telescopes back to su and R is LITERALLY U - su (the brief's G1).  h>0
uses a central difference over +-h/2 of MD, integrated from the PS.

*** THE LOAD-BEARING UNVERIFIED ASSUMPTION ***
The verified 0.0064 ft/ft is the error std of the well's SINGLE SUSTAINED dip
over the whole suffix (rogii_dipprior_falsify).  It is NOT a per-station
gradient accuracy.  This hypothesis needs the gradient to be good at the MD
resolution at which it is applied.  The grad_* DIAGNOSTIC columns MEASURE that
at several scales h.  If the per-station gradient is much worse than 0.0064,
gradient coupling injects HIGH-FREQUENCY NOISE into the rate, and the residual
rate does NOT legitimately revert to zero.

INTEGRITY: surface kriged from OTHER wells only (leave-one-well-out +
--exclude_radius).  Datum from the well's OWN VISIBLE heel (given at inference).
The target well's own markers/TVT are NEVER read by the filter.  Truth enters
ONLY in scoring and in the clearly-labelled grad_*/surf_*/dip_* diagnostics,
which feed nothing.

DOES NOT MODIFY src/tvt/rogii_repro.py -- job 5516369 imports it and its loky
workers re-import it.  The PF is COPIED VERBATIM here and extended; the beta=0,
alpha=0 gate proves the copy is bit-exact.
"""
from __future__ import annotations
import os, sys, time, argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R
from rogii_dipprior import MarkerSurface

SIGMA_GRAD = 0.0064
TAIL_WELLS = ['5f4d2a52', '81bf5923', '4caa7289', 'ab112491', 'bb682ebd',
              '11d0f5ac', '8612b37f', 'd924e971', '05a0ee4d']
TAIL_THRESH = 15.0


# ============================================================================
# PARTICLE FILTER -- verbatim copy of R.run_particle_filter + gradient coupling.
# Every line outside the marked blocks is byte-identical to the original.
# The additions consume NO RNG and are inert when surf_g is None/zero.
# ============================================================================
def run_particle_filter(hw, tw, n_particles=500, seed=42,
                        init_tvt=None, init_rate=None, rate_mean=0.0,
                        surf_u=None, surf_alpha=0.0, surf_sigma=20.0,
                        surf_g=None, g_ps=0.0, mode='u'):
    """mode: 'u'   -> track U (pos), AR(1) rate target = surf_g[i]   (G2 form)
             'res' -> track R = U - su_int, AR(1) rate target = 0    (G1 form)
    surf_g : (len(ev),) per-step dU_surf/dMD ALREADY scaled by beta. None -> off.
    g_ps   : surface gradient at the PS (the g_{-1} of recursion (*)).
    surf_u : (len(ev),) heel-anchored surface U; used ONLY by the alpha level
             term.  The gradient coupling uses surf_g / su_int, never surf_u.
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

    # ---- GRADIENT COUPLING state (no RNG; inert when surf_g is None) --------
    use_g = surf_g is not None
    if use_g:
        gv = np.asarray(surf_g, float)
        gv = np.where(np.isfinite(gv), gv, 0.0)
        dm_all = np.maximum(np.diff(np.concatenate([[last_MD], md_v])), 1.0)
        # su_int: the surface path integrated from the PS.  su_int_ps == ls, so
        # R(PS) == pos - ls: the observed residual at the PS is exactly 0 and
        # NOTHING pulls R back toward 0 thereafter.
        su_int = ls + np.cumsum(gv * dm_all)
        g_prev = float(g_ps) if np.isfinite(g_ps) else 0.0
    if mode == 'res':
        if not use_g:
            gv = np.zeros(len(md_v)); su_int = np.full(len(md_v), ls); g_prev = 0.0
        Rr = pos - ls              # == R(PS); su_int_ps == ls EXACTLY
        rR = rate - g_prev         # so that rR + g_prev == the original init rate

    out_vals = hw['TVT_input'].values.astype(float).copy()
    res = np.empty(len(ev))
    prev_MD = last_MD
    log_lik = 0.0

    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        # ---- propagate ------------------------------------------------------
        if mode == 'res':
            rR = MOM * rR + VN * rng.standard_normal(N)      # reverts to 0 in R-space
            Rr = Rr + rR * dm_step + PN * rng.standard_normal(N)
            pos = Rr + su_int[i]
        elif use_g:
            gi = gv[i]
            rate = gi + MOM * (rate - g_prev) + VN * rng.standard_normal(N)   # (*)
            g_prev = gi
            pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        else:
            rate = rate_mean + MOM * (rate - rate_mean) + VN * rng.standard_normal(N)
            pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = pos - z_v[i]
        tvt_p = np.clip(tvt_p, tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos = tvt_p + z_v[i]
        if mode == 'res':
            Rr = pos - su_int[i]          # re-sync R after the clip

        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d**2, 600.))
        lk = np.maximum(lk, 1e-300)
        # --- optional LEVEL term (G3 / A0).  Consumes no RNG. -----------------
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
            if mode == 'res':
                Rr = Rr[idx] + RP * rng.standard_normal(N)
                rR = rR[idx] + RR * rng.standard_normal(N)
                pos = Rr + su_int[i]
            else:
                pos = pos[idx] + RP * rng.standard_normal(N)
                rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N

        res[i] = float(np.dot(w, pos - z_v[i]))
        prev_MD = md_v[i]

    out_vals[list(ev.index)] = res
    return out_vals, log_lik


def run_pf_seeds(hw, tw, n_particles=500, n_seeds=128, **pf_kw):
    preds, liks = [], []
    for s in range(n_seeds):
        p, ll = run_particle_filter(hw, tw, n_particles=n_particles, seed=s, **pf_kw)
        preds.append(p); liks.append(ll)
    return np.stack(preds, 0), np.array(liks)


# ============================================================================
def make_g(md_ext, su_ext, h):
    """Per-step dU_surf/dMD at the ev stations, from PS-extended arrays.
    h<=0 -> exact per-step increment (su_int then telescopes back to su)."""
    dmd = np.maximum(np.diff(md_ext), 1.0)
    if h <= 0:
        return np.diff(su_ext) / dmd
    n = len(md_ext)
    tgt = md_ext[1:]
    lo = np.searchsorted(md_ext, tgt - h / 2.0, side='left')
    hi = np.minimum(np.searchsorted(md_ext, tgt + h / 2.0, side='right') - 1, n - 1)
    span = md_ext[hi] - md_ext[lo]
    step = np.diff(su_ext) / dmd
    g = np.where(span > 1.0, (su_ext[hi] - su_ext[lo]) / np.maximum(span, 1e-6), step)
    return np.where(np.isfinite(g), g, step)


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def _surf_u(wd, surface, X, Y, Z, ev_idx, ps, last_tvt, r_excl):
    """Heel-anchored surface U along the KNOWN trajectory.  c_w cancels exactly.
    su_ps == last_tvt + Z[ps] == ls identically (see module docstring)."""
    wc = surface.wcode[wd.well_id]
    top = surface.predict(X[ev_idx], Y[ev_idx], wc, exclude_radius=r_excl)
    ps_top = surface.predict(np.array([X[ps]]), np.array([Y[ps]]), wc,
                             exclude_radius=r_excl)[0]
    if not (np.isfinite(ps_top) and np.isfinite(top).mean() > 0.5):
        return None
    c = last_tvt - (ps_top - Z[ps])
    u = top + c
    if not np.isfinite(u).all():
        g = np.isfinite(u)
        if g.sum() < 2:
            return None
        u = np.interp(np.arange(len(u)), np.flatnonzero(g), u[g])
    return u


def process_well(wd, surface, args):
    hw = wd.features.copy().reset_index(drop=True)
    tw = wd.typewell.copy()
    tvt_in = hw['TVT_input'].to_numpy(float)
    ev_idx = np.flatnonzero(~np.isfinite(tvt_in))
    kn_idx = np.flatnonzero(np.isfinite(tvt_in))
    if len(ev_idx) == 0 or wd.tvt_true is None or len(kn_idx) < 10:
        return None
    X = hw['X'].to_numpy(float); Y = hw['Y'].to_numpy(float); Z = hw['Z'].to_numpy(float)
    MD = hw['MD'].to_numpy(float)
    ps = int(kn_idx[-1])
    last_tvt = float(tvt_in[ps]); last_MD = float(MD[ps])
    ls = last_tvt + float(Z[ps])
    truth = np.asarray(wd.tvt_true, float)[ev_idx]
    md_v = MD[ev_idx]; z_v = Z[ev_idx]
    md_ext = np.concatenate([[last_MD], md_v])

    radii = sorted({c['r'] for c in args.configs if c['beta'] > 0 or c['alpha'] > 0})
    su_by_r = {r: _surf_u(wd, surface, X, Y, Z, ev_idx, ps, last_tvt, r) for r in radii}

    tvt_beam = R.run_beam_ensemble(hw, tw)
    _, variant, _, _ = R.selector_well_code(hw)

    out = dict(wid=wd.well_id, n_ev=int(len(ev_idx)),
               md_span=float(md_v[-1] - last_MD))

    # ---- DIAGNOSTICS (truth-using, scoring-only; feed NOTHING) --------------
    u_true_ext = np.concatenate([[ls], truth + z_v])
    dip_true = float((u_true_ext[-1] - ls) / max(md_v[-1] - last_MD, 1.0))
    out['dip_true'] = dip_true
    for r in radii:
        su = su_by_r[r]
        out['has_surf_%g' % r] = su is not None
        if su is None:
            continue
        su_ext = np.concatenate([[ls], su])
        out['surf_rmse_%g' % r] = float(np.sqrt(np.mean(((su - z_v) - truth) ** 2)))
        # per-station gradient accuracy at scale h -- the LOAD-BEARING check.
        for h in (0.0, 200.0, 1000.0, 3000.0):
            ge = make_g(md_ext, su_ext, h) - make_g(md_ext, u_true_ext, h)
            out['grad_err_h%g_r%g' % (h, r)] = float(np.std(ge))
            out['grad_bias_h%g_r%g' % (h, r)] = float(np.mean(ge))
        # sustained-dip error (the quantity the 0.0064 figure actually refers to)
        out['dip_surf_%g' % r] = float((su[-1] - ls) / max(md_v[-1] - last_MD, 1.0))

    for cfg in args.configs:
        lab = cfg['label']
        kw = {}
        need_surf = cfg['beta'] > 0 or cfg['alpha'] > 0
        if need_surf:
            su = su_by_r[cfg['r']]
            if su is None:
                out['sse_' + lab] = np.nan; out['rmse_' + lab] = np.nan
                continue
            su_ext = np.concatenate([[ls], su])
            if cfg['alpha'] > 0:
                kw['surf_u'] = su
                kw['surf_alpha'] = float(cfg['alpha'])
                kw['surf_sigma'] = float(cfg['sigma'] or 20.0)
            if cfg['beta'] > 0:
                g = make_g(md_ext, su_ext, cfg['h'])
                kw['surf_g'] = float(cfg['beta']) * g
                kw['g_ps'] = float(cfg['beta']) * float(g[0])
        kw['mode'] = cfg['mode']
        pred_arr, liks = run_pf_seeds(hw, tw, n_particles=args.n_particles,
                                      n_seeds=args.n_seeds, **kw)
        pf_by_scale = R.blend_pf_seeds(pred_arr, liks)
        full = R.apply_selector_variant(variant, pf_by_scale, tvt_beam, last_tvt, hw=hw, tw=tw)
        p = np.asarray(R.apply_projection(hw, ev_idx, np.asarray(full, float)[ev_idx]), float)
        out['sse_' + lab] = float(np.sum((p - truth) ** 2))
        out['rmse_' + lab] = _rmse(p, truth)
        # realised vs true sustained dip: DOES THE PF OBEY?
        out['dip_real_' + lab] = float((p[-1] + z_v[-1] - ls) / max(md_v[-1] - last_MD, 1.0))
    return out


def build_configs(spec):
    """spec: 'label:mode:beta:h:r:alpha[:sigma]' comma-separated."""
    cfgs = []
    for s in spec.split(','):
        p = s.split(':')
        cfgs.append(dict(label=p[0], mode=p[1], beta=float(p[2]), h=float(p[3]),
                         r=float(p[4]), alpha=float(p[5]),
                         sigma=(float(p[6]) if len(p) > 6 and p[6] else None)))
    return cfgs


DEFAULT_SPEC = (
    'ctrl:u:0:0:0:0,'                       # GATE 1: must equal saved incumbent
    'A0_a.05_r500:u:0:0:500:0.05,'          # HARNESS CHECK: must give 9.9354
    'A0_a.05_r1000:u:0:0:1000:0.05,'
    # --- G1 gradient-coupling scale sweep (h=0 is the brief's LITERAL R=U-su)
    'G1_h0_r500:res:1:0:500:0,'
    'G1_h200_r500:res:1:200:500:0,'
    'G1_h1000_r500:res:1:1000:500:0,'
    'G1_h3000_r500:res:1:3000:500:0,'
    'G1_hInf_r500:res:1:1e9:500:0,'         # g == const sustained dip == variant (a)
    # --- exclusion-radius robustness (prediction iv)
    'G1_h1000_r1000:res:1:1000:1000:0,'
    'G1_h3000_r1000:res:1:3000:1000:0,'
    'G1_hInf_r1000:res:1:1e9:1000:0,'
    # --- GATE 2: algebraic identity G1 == G2
    'G2_h1000_r500:u:1:1000:500:0,'
    # --- beta sweep (control -> full coupling)
    'G1b.5_h1000_r500:res:0.5:1000:500:0,'
    'G1b.25_h1000_r500:res:0.25:1000:500:0,'
    # --- G3: G1 + WEAK level term
    'G3_h1000_a.01_r500:res:1:1000:500:0.01,'
    'G3_h1000_a.05_r500:res:1:1000:500:0.05'
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_wells', type=int, default=28)
    ap.add_argument('--n_seeds', type=int, default=128)
    ap.add_argument('--n_particles', type=int, default=500)
    ap.add_argument('--marker', default='ASTNU')
    ap.add_argument('--configs', default=DEFAULT_SPEC)
    ap.add_argument('--jobs', type=int, default=28)
    ap.add_argument('--npz', default='/home/hice1/kpatel3009/scratch/rogii/repro/multimodal_candidates.npz')
    ap.add_argument('--out_json', default='')
    args = ap.parse_args()
    args.configs = build_configs(args.configs)

    t0 = time.time()
    wells = load_dataset(data_root(), 'train')
    wells = {w: d for w, d in wells.items() if d.tvt_true is not None and d.tops is not None}
    print('[load] %d wells %.0fs' % (len(wells), time.time() - t0), flush=True)
    surface = MarkerSurface(wells, marker=args.marker)
    print('[surface] %d bins marker=%s %.0fs' % (len(surface.bx), args.marker, time.time() - t0), flush=True)

    z = np.load(args.npz, allow_pickle=True)
    base = {w: float(np.asarray(z['rmse'][i], float)[0]) for i, w in enumerate(z['wids'])}
    del z

    if args.n_wells > 0:
        wids = [w for w in TAIL_WELLS if w in wells]
        for w in sorted(wells):
            if len(wids) >= args.n_wells:
                break
            if w not in wids:
                wids.append(w)
    else:
        wids = sorted(wells)
    labs = [c['label'] for c in args.configs]
    print('[run] %d wells jobs=%d n_seeds=%d configs(%d)=%s'
          % (len(wids), args.jobs, args.n_seeds, len(labs), labs), flush=True)

    from joblib import Parallel, delayed

    def one(wid):
        t = time.time()
        try:
            r = process_well(wells[wid], surface, args)
        except Exception as e:
            import traceback
            print('[ERR] %s %r\n%s' % (wid, e, traceback.format_exc()), flush=True)
            return None
        if r is not None:
            r['base'] = base.get(wid, np.nan)
            print('[well] %-10s base=%7.3f %s  %.0fs'
                  % (wid, r['base'],
                     ' '.join('%s=%7.3f' % (l, r.get('rmse_' + l, np.nan)) for l in labs),
                     time.time() - t), flush=True)
        return r

    res = [r for r in Parallel(n_jobs=args.jobs, backend='loky')(delayed(one)(w) for w in wids)
           if r is not None]

    if args.out_json:
        import json
        json.dump([{k: (bool(v) if isinstance(v, (bool, np.bool_)) else
                        float(v) if isinstance(v, (int, float, np.floating)) else v)
                    for k, v in r.items()} for r in res], open(args.out_json, 'w'), indent=1)
        print('wrote ' + args.out_json, flush=True)

    # ---- GATE 1: beta=0,alpha=0 vs saved incumbent -------------------------
    d = np.array([abs(r['rmse_ctrl'] - r['base']) for r in res if np.isfinite(r['base'])])
    print('\n=== GATE 1: ctrl vs saved incumbent (bit-exactness of the PF copy) ===')
    print('   n=%d  max|drmse|=%.3e  %s' % (len(d), d.max() if len(d) else np.nan,
          'OK - copy is bit-exact' if (len(d) and d.max() < 1e-9)
          else '*** BROKEN HARNESS - DO NOT TRUST NUMBERS ***'))

    # ---- GATE 2: G1 vs G2 (algebraic identity; fp assoc order differs) -----
    if 'G1_h1000_r500' in labs and 'G2_h1000_r500' in labs:
        dd = np.array([abs(r['rmse_G1_h1000_r500'] - r['rmse_G2_h1000_r500']) for r in res
                       if np.isfinite(r.get('rmse_G1_h1000_r500', np.nan))
                       and np.isfinite(r.get('rmse_G2_h1000_r500', np.nan))])
        print('\n=== GATE 2: G1 vs G2, ALGEBRAICALLY IDENTICAL estimators ===')
        print('   n=%d  max|drmse|=%.3e median=%.3e' % (len(dd), dd.max() if len(dd) else np.nan,
                                                        np.median(dd) if len(dd) else np.nan))
        print('   (they differ only in fp association order; divergence = fp chaos'
              ' amplified by resampling, NOT a mechanism difference)')

    # ---- per-station gradient quality: THE LOAD-BEARING ASSUMPTION ---------
    print('\n=== DIAGNOSTIC: surface gradient error std vs SCALE h (r=500) ===')
    print('   the verified 0.0064 is the SUSTAINED (whole-suffix) dip error, NOT')
    print('   per-station.  Gradient coupling applies g at scale h, so h is what matters.')
    for h in (0.0, 200.0, 1000.0, 3000.0):
        v = np.array([r['grad_err_h%g_r500' % h] for r in res
                      if np.isfinite(r.get('grad_err_h%g_r500' % h, np.nan))])
        b = np.array([r['grad_bias_h%g_r500' % h] for r in res
                      if np.isfinite(r.get('grad_bias_h%g_r500' % h, np.nan))])
        if len(v):
            print('   h=%-6g n=%2d  err_std median=%.4f p90=%.4f | |bias| median=%.4f'
                  '   (vs sustained-dip 0.0064)'
                  % (h, len(v), np.median(v), np.percentile(v, 90), np.median(np.abs(b))))
    ds = np.array([[r['dip_true'], r.get('dip_surf_500', np.nan)] for r in res])
    ok = np.isfinite(ds).all(1)
    if ok.sum() > 2:
        e = ds[ok, 1] - ds[ok, 0]
        print('   SUSTAINED dip (r=500): err std=%.4f corr=%.3f n=%d  [expect ~0.0064/0.983]'
              % (np.std(e), np.corrcoef(ds[ok, 0], ds[ok, 1])[0, 1], ok.sum()))

    # ---- ALL / TAIL / GOOD split (tail defined by the ctrl run) ------------
    tail = [r for r in res if r['rmse_ctrl'] > TAIL_THRESH]
    good = [r for r in res if r['rmse_ctrl'] <= TAIL_THRESH]
    print('\n=== GRADIENT COUPLING vs LEVEL ATTRACTION: %d smoke wells'
          ' (TAIL-ENRICHED: %d tail / %d good) ===' % (len(res), len(tail), len(good)))
    print('    POOLED IS NOT COMPARABLE TO THE 773-WELL 10.1420 (smoke is tail-enriched).')
    print('    Compare ONLY against ctrl on these same wells.')
    print('   %-20s %8s %8s %8s %8s   %-10s %s'
          % ('config', 'ALL', 'TAIL', 'GOOD', 'dALL', 'good_worse', 'dip_err'))

    def pooled(rs, lab):
        n = sum(r['n_ev'] for r in rs if np.isfinite(r.get('sse_' + lab, np.nan)))
        s = sum(r['sse_' + lab] for r in rs if np.isfinite(r.get('sse_' + lab, np.nan)))
        return float(np.sqrt(s / n)) if n else np.nan

    p0 = pooled(res, 'ctrl')
    for l in labs:
        gw = sum(1 for r in good if np.isfinite(r.get('rmse_' + l, np.nan))
                 and r['rmse_' + l] > r['rmse_ctrl'] + 1e-9)
        de = np.array([r['dip_real_' + l] - r['dip_true'] for r in res
                       if np.isfinite(r.get('dip_real_' + l, np.nan))])
        print('   %-20s %8.4f %8.4f %8.4f %+8.4f   %-10s %.4f'
              % (l, pooled(res, l), pooled(tail, l), pooled(good, l),
                 pooled(res, l) - p0, '%d/%d' % (gw, len(good)),
                 np.std(de) if len(de) else np.nan), flush=True)

    print('\n=== per-well RMSE ===')
    print('   %-10s %7s %8s %s' % ('well', 'ctrl', 'surf500', ' '.join('%9s' % l[:9] for l in labs[1:])))
    for r in sorted(res, key=lambda r: -r['rmse_ctrl']):
        print('   %-10s %7.3f %8.2f %s'
              % (r['wid'], r['rmse_ctrl'], r.get('surf_rmse_500', np.nan),
                 ' '.join('%9.3f' % r.get('rmse_' + l, np.nan) for l in labs[1:])))
    print('\n[total] %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
