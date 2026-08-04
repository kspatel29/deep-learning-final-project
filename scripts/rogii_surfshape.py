#!/usr/bin/env python
"""TASK: SHAPE-based surface observation terms in the PF, vs the ABSOLUTE one.

=== THE ALGEBRA, RE-DERIVED (this changes the framing of the task) ===========
The brief hypothesises that the existing ABSOLUTE fusion term is buggy because
"c_w is calibrated on the visible heel, so any error in that ONE constant biases
the ENTIRE suffix".  Reading the incumbent code (scripts/rogii_surffuse.py):

    c = last_tvt - (ps_top - Z[ps])          # datum from the well's own heel
    u = top + c

Substitute:  u_i = top_i - top_ps + (last_tvt + Z[ps]) = top_i - top_ps + U(ps).
=> if top -> top + k for ANY constant k, then ps_top -> ps_top + k, c -> c - k,
   and u is UNCHANGED.  c_w CANCELS EXACTLY AND STRUCTURALLY IN A0 ALREADY.

So A0 is *already* an increment-from-the-PS form.  With marker = U + c_w + eps
(eps = kriging error field), the surface's residual error along the path is

    u_i - U_i = eps_i - eps_ps          (NOT c_w, and NOT a free constant)

i.e. the error is PINNED TO ZERO AT THE PS and grows away from it.  The verified
facts fit this exactly: the along-path GRADIENT is excellent (err std 0.0064,
corr 0.983) => eps varies SLOWLY in space; but integrating a slowly-varying
(systematic) gradient error over thousands of ft of MD accumulates a RAMP:
0.0064 ft/ft x 4500 ft ~= 29 ft -- which is precisely the scale of the observed
"bad absolute predictor" (median 8.01, p90 24.49, catastrophes 29-110 ft).

=> REVISED MECHANISM (the thing this script tests): the defect in A0 is not a
   datum constant, it is the UNBOUNDED INTEGRATION OF A SYSTEMATIC GRADIENT
   ERROR.  The fix is therefore not "difference away c_w" (already done) but
   "TRUST THE SURFACE ONLY OVER A FINITE MD SCALE h", capping the injected
   surface error at ~0.0064*h ft instead of 0.0064*L_suffix.

=== VARIANTS ================================================================
State U = pos = TVT + Z.  su = surf_u (heel-anchored surface U along the path).
  A0  'abs'  : lk *= exp(-0.5 a ((pos - su)/sig)^2)                [incumbent]
  S1  'diff' : lk *= exp(-0.5 a (((pos - pos_j) - (su_i - su_j))/sig)^2)
               j = the step ~h ft of MD behind i; per-particle LINEAGE history
               (ring buffer, reindexed on resample).  Exact increment form.
  S2  'hp'   : per-particle EMA b (MD scale h), surface EMA bs:
               lk *= exp(-0.5 a (((pos - b) - (su_i - bs_i))/sig)^2)
               Soft/leaky S1.  h -> inf reduces EXACTLY to A0 (b freezes at the
               PS); h -> 0 makes it inert.  ONE KNOB SPANNING A0 -> LOCAL.
  S3  'rate' : lk *= exp(-0.5 a ((rate - g_i)/sig_r)^2), g = dsu/dMD.

All shape forms are invariant to su -> su + const BY CONSTRUCTION (structural,
not fitted).  None of them consume RNG => surf_alpha=0 is BIT-EXACTLY the
incumbent, and the gate in the driver proves it against the saved 10.1420 pool.

SIGMA CONVENTION (so that alpha is comparable across forms and lags): the
MEASURED surface gradient error std is 0.0064 ft/ft (rogii_dipprior_falsify, on
all 773).  Therefore the natural scale of the surface's error over an MD lag h
is 0.0064*h ft.  Defaults: sig_diff = sig_hp = 0.0064*h, sig_rate = 0.0064.
alpha = 1 is then the STATISTICALLY CORRECT Bayesian fusion weight, not a tuned
one -- a falsifiable prediction, not a knob we fit on the smoke.
A0 keeps sig = 20 ft so its alpha sweep is directly comparable to the existing
published table (alpha=0.05 -> 9.9354 on these same 28 wells).

INTEGRITY: the surface is kriged from OTHER wells only (leave-one-well-out +
--exclude_radius).  The datum is taken from the well's OWN VISIBLE HEEL, which
is given at inference.  The target well's own markers/TVT are NEVER read.
Truth is used ONLY for final scoring (and for the clearly-labelled surf_*
DIAGNOSTIC columns, which feed nothing).

DOES NOT MODIFY src/tvt/rogii_repro.py -- job 5516369 imports it and its loky
workers re-import it.  run_particle_filter is COPIED VERBATIM here and extended;
the alpha=0 gate proves the copy is bit-exact.
"""
from __future__ import annotations
import os, sys, time, argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R
from rogii_dipprior import MarkerSurface

SIGMA_GRAD = 0.0064          # MEASURED surface-gradient error std (n=773)

TAIL_WELLS = ['5f4d2a52', '81bf5923', '4caa7289', 'ab112491', 'bb682ebd',
              '11d0f5ac', '8612b37f', 'd924e971', '05a0ee4d']
# the 8 wells the brief calls TAIL (base RMSE > 15); 05a0ee4d is the regression
# case and is NOT a tail well -- it is classified by its own base RMSE below.
TAIL_THRESH = 15.0


# ============================================================================
# PARTICLE FILTER -- verbatim copy of R.run_particle_filter + shape terms.
# Every line outside the "SURFACE TERM" blocks is byte-identical to the
# original; the additions consume no RNG and are skipped when surf_alpha=0.
# ============================================================================
def run_particle_filter(hw, tw, n_particles=500, seed=42,
                        init_tvt=None, init_rate=None, rate_mean=0.0,
                        surf_u=None, surf_alpha=0.0, surf_sigma=20.0,
                        surf_form='abs', surf_lag_j=None, surf_lam=None,
                        surf_g=None):
    """surf_form: 'abs' (A0) | 'diff' (S1) | 'hp' (S2) | 'rate' (S3).

    surf_lag_j : (len(ev),) int, for 'diff'. j[i] = index of the step ~h ft of
                 MD behind step i, or -1 to disable the term at step i.
    surf_lam   : (len(ev),) float, for 'hp'. lam[i] = exp(-dMD_i/h), the EMA
                 retention factor for step i.
    surf_g     : (len(ev),) float, for 'rate'. dU_surf/dMD at step i.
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

    # ---- SURFACE TERM state (no RNG; inert unless surf_alpha>0) ------------
    use_surf = surf_u is not None and surf_alpha > 0.0
    hist = None; ring = 0; b = None; bs = None
    if use_surf and surf_form == 'diff':
        # ring buffer of per-particle LINEAGE history; depth = max lag in steps
        jj = np.asarray(surf_lag_j, dtype=np.int64)
        ii = np.arange(len(md_v))
        lag_steps = (ii - jj)[jj >= 0]
        Lmax = int(lag_steps.max()) if len(lag_steps) else 1
        hist = np.empty((max(Lmax, 1) + 1, N), dtype=np.float64)
    if use_surf and surf_form == 'hp':
        # Each EMA is anchored at its OWN value at the PS: the particle EMA at
        # ls (where U is OBSERVED = last_tvt + last_Z), the surface EMA at
        # su[0].  Two properties follow, and both are unit-tested:
        #   * su -> su + k shifts bs by k => the term is EXACTLY shift-invariant
        #     (pure SHAPE, no level information from the surface's datum);
        #   * su[0] == ls to within one step of dip (~0.02 ft) because the datum
        #     is heel-pinned, so h -> inf still reduces to A0 => h is a clean
        #     single knob spanning A0 (h=inf) -> inert (h=0).
        b = np.full(N, ls, dtype=np.float64)   # per-particle EMA of pos
        bs = float(surf_u[0]) if np.isfinite(surf_u[0]) else ls   # surface EMA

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

        # --- surface (structural) observation term --------------------------
        if use_surf:
            su = surf_u[i]
            if surf_form == 'diff':
                hist[i % hist.shape[0]] = pos
            if surf_form == 'hp':
                lam = surf_lam[i]
                b = lam * b + (1.0 - lam) * pos
                bs = lam * bs + (1.0 - lam) * (su if np.isfinite(su) else bs)
            dsx = None
            if surf_form == 'abs':
                if np.isfinite(su):
                    dsx = (pos - su) / surf_sigma
            elif surf_form == 'diff':
                j = int(surf_lag_j[i])
                if j >= 0 and np.isfinite(su) and np.isfinite(surf_u[j]):
                    pj = hist[j % hist.shape[0]]
                    dsx = ((pos - pj) - (su - surf_u[j])) / surf_sigma
            elif surf_form == 'hp':
                if np.isfinite(su):
                    dsx = ((pos - b) - (su - bs)) / surf_sigma
            elif surf_form == 'rate':
                g = surf_g[i]
                if np.isfinite(g):
                    dsx = (rate - g) / surf_sigma
            if dsx is not None:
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
            # the shape terms are per-particle STATE -> must follow the lineage
            if use_surf and hist is not None:
                hist = hist[:, idx]
            if use_surf and b is not None:
                b = b[idx]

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
# per-step helpers for the shape terms (depend only on md/su -> precomputed)
# ============================================================================
def make_lag_j(md_v, h):
    """j[i] = largest j with md_v[j] <= md_v[i]-h, else -1 (term off: warm-up)."""
    j = np.searchsorted(md_v, md_v - float(h), side='right') - 1
    j = np.minimum(j, np.arange(len(md_v)) - 1)   # strictly behind i
    j[j < 0] = -1
    return j.astype(np.int64)


def make_lam(md_v, last_MD, h):
    dm = np.diff(np.concatenate([[last_MD], md_v]))
    dm = np.maximum(dm, 1.0)
    return np.exp(-dm / float(h))


def make_g(md_v, su, h):
    """Central difference of su over an MD lag ~h -> dU_surf/dMD."""
    lo = np.searchsorted(md_v, md_v - h / 2.0, side='left')
    hi = np.minimum(np.searchsorted(md_v, md_v + h / 2.0, side='right'), len(md_v) - 1)
    dmd = md_v[hi] - md_v[lo]
    g = np.where(dmd > 1.0, (su[hi] - su[lo]) / np.maximum(dmd, 1e-6), np.nan)
    return g


# ============================================================================
CONFIGS = None   # built in main()


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def _surf_u(wd, surface, hw, X, Y, Z, ev_idx, ps, last_tvt, r_excl):
    """Heel-anchored surface U along the KNOWN trajectory. c_w cancels exactly."""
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
    truth = np.asarray(wd.tvt_true, float)[ev_idx]
    md_v = MD[ev_idx]

    radii = sorted({c['r'] for c in args.configs if c['alpha'] > 0})
    su_by_r = {r: _surf_u(wd, surface, hw, X, Y, Z, ev_idx, ps, last_tvt, r) for r in radii}

    tvt_beam = R.run_beam_ensemble(hw, tw)
    _, variant, _, _ = R.selector_well_code(hw)

    out = dict(wid=wd.well_id, n_ev=int(len(ev_idx)),
               md_span=float(md_v[-1] - last_MD))
    # ---- surface DIAGNOSTICS (truth-using, scoring-only; feed nothing) -----
    for r in radii:
        su = su_by_r[r]
        out['has_surf_%g' % r] = su is not None
        if su is None:
            out['surf_rmse_%g' % r] = np.nan
            out['surf_hp200_%g' % r] = np.nan
            continue
        err = (su - Z[ev_idx]) - truth          # = eps_i - eps_ps
        out['surf_rmse_%g' % r] = float(np.sqrt(np.mean(err ** 2)))
        # how much of that error is a SLOW RAMP vs local? high-pass the error at
        # 200 ft. If the ramp story is right, hp200 << rmse.
        lam = make_lam(md_v, last_MD, 200.0)
        e_ema = np.empty_like(err); acc = 0.0
        for i in range(len(err)):
            acc = lam[i] * acc + (1 - lam[i]) * err[i]
            e_ema[i] = acc
        out['surf_hp200_%g' % r] = float(np.sqrt(np.mean((err - e_ema) ** 2)))

    for cfg in args.configs:
        lab = cfg['label']
        kw = {}
        if cfg['alpha'] > 0:
            su = su_by_r[cfg['r']]
            if su is None:
                out['sse_' + lab] = np.nan; out['rmse_' + lab] = np.nan
                continue
            form = cfg['form']; h = cfg.get('h', 0.0)
            sig = cfg.get('sigma')
            kw = dict(surf_u=su, surf_alpha=float(cfg['alpha']), surf_form=form)
            if form == 'abs':
                kw['surf_sigma'] = float(sig if sig else 20.0)
            elif form == 'diff':
                kw['surf_lag_j'] = make_lag_j(md_v, h)
                kw['surf_sigma'] = float(sig if sig else SIGMA_GRAD * h)
            elif form == 'hp':
                kw['surf_lam'] = make_lam(md_v, last_MD, h)
                kw['surf_sigma'] = float(sig if sig else SIGMA_GRAD * h)
            elif form == 'rate':
                kw['surf_g'] = make_g(md_v, su, h)
                kw['surf_sigma'] = float(sig if sig else SIGMA_GRAD)
        pred_arr, liks = run_pf_seeds(hw, tw, n_particles=args.n_particles,
                                      n_seeds=args.n_seeds, **kw)
        pf_by_scale = R.blend_pf_seeds(pred_arr, liks)
        full = R.apply_selector_variant(variant, pf_by_scale, tvt_beam, last_tvt, hw=hw, tw=tw)
        p = np.asarray(R.apply_projection(hw, ev_idx, np.asarray(full, float)[ev_idx]), float)
        out['sse_' + lab] = float(np.sum((p - truth) ** 2))
        out['rmse_' + lab] = _rmse(p, truth)
    return out


def build_configs(spec):
    """spec: 'label:form:alpha:h:r[:sigma]' comma-separated. alpha=0 -> control."""
    cfgs = []
    for s in spec.split(','):
        p = s.split(':')
        cfgs.append(dict(label=p[0], form=p[1], alpha=float(p[2]), h=float(p[3]),
                         r=float(p[4]), sigma=(float(p[5]) if len(p) > 5 and p[5] else None)))
    return cfgs


DEFAULT_SPEC = (
    'ctrl:abs:0:0:0,'                      # gate: must equal the saved incumbent
    'A0_a.05_r500:abs:0.05:0:500,'         # incumbent best-known (table: 9.9354)
    'A0_a.05_r1000:abs:0.05:0:1000,'       # A0 under radius exclusion   (iii)
    'S2_h200_a1_r500:hp:1:200:500,'
    'S2_h200_a4_r500:hp:4:200:500,'
    'S2_h1000_a1_r500:hp:1:1000:500,'
    'S1_h200_a1_r500:diff:1:200:500,'
    'S3_h200_a1_r500:rate:1:200:500,'
    'S2_h200_a1_r1000:hp:1:200:1000'       # shape form under exclusion  (iii)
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

    wids = [w for w in TAIL_WELLS if w in wells]
    for w in sorted(wells):
        if len(wids) >= args.n_wells:
            break
        if w not in wids:
            wids.append(w)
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

    # ---- GATE --------------------------------------------------------------
    d = np.array([abs(r['rmse_ctrl'] - r['base']) for r in res if np.isfinite(r['base'])])
    print('\n=== GATE: alpha=0 vs saved incumbent (bit-exactness of the PF copy) ===')
    ok = len(d) and d.max() < 1e-9
    print('   n=%d  max|drmse|=%.3e  %s' % (len(d), d.max() if len(d) else np.nan,
          'OK - copy is bit-exact' if ok else '*** BROKEN HARNESS - DO NOT TRUST NUMBERS ***'))

    # ---- ALL / TAIL / GOOD split (tail defined by the alpha=0 CONTROL) -----
    tail = [r for r in res if r['rmse_ctrl'] > TAIL_THRESH]
    good = [r for r in res if r['rmse_ctrl'] <= TAIL_THRESH]
    print('\n=== SHAPE vs ABSOLUTE surface fusion: %d smoke wells (TAIL-ENRICHED:'
          ' %d tail / %d good) ===' % (len(res), len(tail), len(good)))
    print('    pooled RMSE is NOT comparable to the 773-well 10.1420 -- compare'
          ' ONLY against ctrl on these wells.')
    print('   %-20s %8s %8s %8s %8s   %s' % ('config', 'ALL', 'TAIL', 'GOOD', 'dALL', 'good_worse'))

    def pooled(rs, lab):
        n = sum(r['n_ev'] for r in rs if np.isfinite(r.get('sse_' + lab, np.nan)))
        s = sum(r['sse_' + lab] for r in rs if np.isfinite(r.get('sse_' + lab, np.nan)))
        return float(np.sqrt(s / n)) if n else np.nan

    p0 = pooled(res, 'ctrl')
    for l in labs:
        gw = sum(1 for r in good if np.isfinite(r.get('rmse_' + l, np.nan))
                 and r['rmse_' + l] > r['rmse_ctrl'] + 1e-9)
        print('   %-20s %8.4f %8.4f %8.4f %+8.4f   %d/%d'
              % (l, pooled(res, l), pooled(tail, l), pooled(good, l),
                 pooled(res, l) - p0, gw, len(good)), flush=True)

    # ---- per-well table ----------------------------------------------------
    print('\n=== per-well RMSE ===')
    print('   %-10s %7s %7s %7s %s' % ('well', 'ctrl', 'surf500', 'hp200', ' '.join('%9s' % l[:9] for l in labs[1:])))
    for r in sorted(res, key=lambda r: -r['rmse_ctrl']):
        print('   %-10s %7.3f %7.1f %7.2f %s'
              % (r['wid'], r['rmse_ctrl'], r.get('surf_rmse_500', np.nan),
                 r.get('surf_hp200_500', np.nan),
                 ' '.join('%9.3f' % r.get('rmse_' + l, np.nan) for l in labs[1:])))

    print('\n[total] %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
