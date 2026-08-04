"""DIP PRIOR: give the PF the right sustained dip up front, from the gradient of
the neighbour-kriged marker surface along the well's own (known) X/Y path.

WHY (falsifier (a), MEASURED on full 773 -- scripts/rogii_dipprior_falsify.py):
  error std of (true sustained dip - estimate)
      ir  (PF's heel estimate)        0.0161   corr +0.897   -> 72 ft drift @4500ft
      surface gradient   r=0          0.0064   corr +0.983   -> 29 ft
      surface gradient   r=500        0.0064   corr +0.983   -> 29 ft
  i.e. 2.5x tighter AND flat under spatial exclusion (not living off near
  neighbours).  The PF's rate model mean-reverts to ZERO (MOM=0.998) while the
  true suffix dip is a sustained ~0.0245 -> pure drift.  Setting rate_mean=r_hat
  removes the misspecification at ONE PF run per well instead of 424.

ALGEBRA: marker_j = TVT + Z + c_{w,j} = U + c_{w,j}.  The per-well constant
c_{w,j} CANCELS in any along-path difference, so the surface GRADIENT estimates
dU/dMD with NO calibration constant.  (The surface's absolute LEVEL still needs
the constant; that is absorbed on the known heel -- see tvt_surf below.)

LEAKAGE: the target well's own marker rows and own TVT are NEVER used to build
r_hat or tvt_surf (leave-one-well-out always; --exclude_radius R additionally
drops every neighbour bin within R ft).  Truth enters ONLY in scoring.

DOES NOT MODIFY src/tvt/rogii_repro.py (job 5515763 imports it) -- the per-seed
loop is re-implemented here against the existing rate_mean/init_rate knobs.
"""
from __future__ import annotations
import os, sys, time, json, argparse
import numpy as np

sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R
from scipy.spatial import cKDTree

TAIL_THRESH = 15.0
SIGMA_RHAT = 0.0064          # MEASURED error std of r_hat (falsifier (a), n=773)


# ---------------------------------------------------------------------------
# neighbour marker surface (leave-one-WELL-out + optional radius exclusion)
# ---------------------------------------------------------------------------
class MarkerSurface:
    def __init__(self, wells, marker='ASTNU', cell_ft=150.0, k=48, k_pool=512):
        xs, ys, ms, ws = [], [], [], []
        self.wcode = {w: i for i, w in enumerate(sorted(wells))}
        for wid, wd in wells.items():
            if wd.tops is None or marker not in wd.tops.columns:
                continue
            m = wd.tops[marker].to_numpy(float)
            good = np.isfinite(m)
            if not good.any():
                continue
            xs.append(wd.features['X'].to_numpy(float)[good])
            ys.append(wd.features['Y'].to_numpy(float)[good])
            ms.append(m[good])
            ws.append(np.full(int(good.sum()), self.wcode[wid], dtype=np.int64))
        x = np.concatenate(xs); y = np.concatenate(ys)
        m = np.concatenate(ms); w = np.concatenate(ws)
        gx = np.round(x / cell_ft).astype(np.int64)
        gy = np.round(y / cell_ft).astype(np.int64)
        key = (w * 1_000_003 + gx) * 1_000_003 + gy
        o = np.argsort(key)
        key, x, y, m, w = key[o], x[o], y[o], m[o], w[o]
        bnd = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1, [len(key)]])
        bx, by, bm, bw = [], [], [], []
        for i in range(len(bnd) - 1):
            sl = slice(bnd[i], bnd[i + 1])
            bx.append(x[sl].mean()); by.append(y[sl].mean())
            bm.append(np.median(m[sl])); bw.append(w[sl][0])
        self.bx = np.array(bx); self.by = np.array(by)
        self.bm = np.array(bm); self.bw = np.array(bw)
        self.k, self.k_pool = int(k), int(k_pool)
        self.tree = cKDTree(np.column_stack([self.bx, self.by]))
        self.marker = marker

    def predict(self, X, Y, exclude_wcode, exclude_radius=0.0):
        """Local plane over the k nearest bins that are NOT the target well and
        (if exclude_radius>0) NOT within R ft of the query point."""
        Q = np.column_stack([np.asarray(X, float), np.asarray(Y, float)])
        kp = min(self.k_pool, len(self.bx))
        dist, idx = self.tree.query(Q, k=kp, workers=1)
        dist = np.atleast_2d(dist); idx = np.atleast_2d(idx)
        out = np.full(len(Q), np.nan)
        for i in range(len(Q)):
            c = idx[i]; d = dist[i]
            keep = self.bw[c] != exclude_wcode
            if exclude_radius > 0:
                keep &= d > exclude_radius
            c = c[keep]
            if len(c) < 6:
                continue
            c = c[:self.k]
            px, py, pm = self.bx[c], self.by[c], self.bm[c]
            A = np.column_stack([px - Q[i, 0], py - Q[i, 1], np.ones(len(c))])
            try:
                coef, *_ = np.linalg.lstsq(A, pm, rcond=None)
            except Exception:
                continue
            out[i] = coef[2]
        return out


def _rmse(a, b):
    e = np.asarray(a, float) - np.asarray(b, float)
    return float(np.sqrt(np.mean(e * e)))


def _tw_arrays(tw):
    s = tw.sort_values('TVT')
    return (s['TVT'].to_numpy(float), s['GR'].fillna(s['GR'].mean()).to_numpy(float))


# ---------------------------------------------------------------------------
# per-seed PF pool with the rate_mean / init_rate knobs (rogii_repro untouched)
# ---------------------------------------------------------------------------
def pf_pool(hw, tw, n_particles, n_seeds, rate_mean=0.0, init_rate=None):
    preds, liks = [], []
    for s in range(n_seeds):
        p, ll = R.run_particle_filter(hw, tw, n_particles=n_particles, seed=s,
                                      rate_mean=rate_mean, init_rate=init_rate)
        preds.append(p); liks.append(ll)
    return np.stack(preds, 0), np.array(liks)


# ---------------------------------------------------------------------------
# PF POSTERIOR-CONFIDENCE features (per eval station, from the 128-seed cloud).
# NO TRUTH -- pure PF internals.  These are the SELECTOR signal: on true
# branch-flip wells the seed cloud is SPREAD / multimodal ("about to flip");
# on grfree-blowup wells the PF is CONFIDENT (tight seeds) and correct.
# ---------------------------------------------------------------------------
CONF_STATION_KEYS = ('std', 'wstd', 'iqr', 'gapratio', 'bimod', 'meandev')


def conf_features(pool, liks, ev_idx, scale):
    """From pool (n_seeds, n_full_rows) raw per-seed TVT and per-seed total
    log-lik `liks`, compute per-eval-station spread / multimodality of the seed
    cloud (softmax weights identical to finish()).  Returns per-station (n_ev,)
    arrays + per-well scalars.  Truth-free."""
    S = np.asarray(pool, float)[:, ev_idx]                 # (n_seeds, n_ev)
    ln = liks - liks.max()
    w = np.exp(ln / float(scale)); w = w / (w.sum() + 1e-30)
    mean = S.mean(0)
    wmean = (w[:, None] * S).sum(0)
    std = S.std(0)                                         # unweighted seed spread
    wstd = np.sqrt(np.maximum((w[:, None] * (S - wmean) ** 2).sum(0), 0.0))
    p25, p75 = np.percentile(S, [25, 75], axis=0)
    iqr = p75 - p25
    Ssort = np.sort(S, axis=0)
    maxgap = np.diff(Ssort, axis=0).max(0)                 # split-cloud signal
    gapratio = maxgap / (std + 1e-9)
    m = S - mean
    var = (m ** 2).mean(0) + 1e-12
    skew = (m ** 3).mean(0) / var ** 1.5
    kurt = (m ** 4).mean(0) / var ** 2
    bimod = (skew ** 2 + 1.0) / kurt                       # Sarle: >0.555 ~ bimodal
    meandev = np.abs(mean - wmean)                         # lik pull vs raw centroid
    Neff = float(1.0 / (np.sum(w ** 2) + 1e-30))
    lik_spread = float(np.std(liks))
    lik_gap = float(np.sort(liks)[-1] - np.median(liks))
    return (dict(std=std, wstd=wstd, iqr=iqr, gapratio=gapratio,
                 bimod=bimod, meandev=meandev),
            dict(Neff=Neff, lik_spread=lik_spread, lik_gap=lik_gap))


def process_well(wd, surface, args):
    hw = wd.features.copy().reset_index(drop=True)
    tw = wd.typewell.copy()
    tvt_in = hw['TVT_input'].to_numpy(float)
    ev_idx = np.flatnonzero(~np.isfinite(tvt_in))
    kn_idx = np.flatnonzero(np.isfinite(tvt_in))
    if len(ev_idx) < 50 or len(kn_idx) < 10 or wd.tvt_true is None:
        return None
    truth = np.asarray(wd.tvt_true, float)[ev_idx]
    MD = hw['MD'].to_numpy(float); Z = hw['Z'].to_numpy(float)
    X = hw['X'].to_numpy(float); Y = hw['Y'].to_numpy(float)
    ps = int(kn_idx[-1]); end = int(ev_idx[-1])
    dMD = MD[end] - MD[ps]
    last_tvt = float(tvt_in[ps])

    _, variant, _, _ = R.selector_well_code(hw)
    scale, beam_w, hold_w = R.parse_selector_variant(variant)
    tvt_beam = R.run_beam_ensemble(hw, tw)
    tw_tvt, tw_gr = _tw_arrays(tw)

    def finish(pred_arr, liks):
        """production B_sel_proj tail: lik-weighted seed blend -> selector
        variant (beam/hold) -> structural projection. Identical to
        rogii_topk_oracle.finish()."""
        ln = liks - liks.max()
        w = np.exp(ln / float(scale)); w /= w.sum()
        base = (w[:, None] * pred_arr).sum(0)
        pred = (1.0 - beam_w) * base + beam_w * np.asarray(tvt_beam, float)
        pred = (1.0 - hold_w) * pred + hold_w * last_tvt
        return np.asarray(R.apply_projection(hw, ev_idx, pred[ev_idx]), float), base

    def realised_dip(base_full):
        """dU/dMD actually achieved by the raw PF blend. NO TRUTH -> legal."""
        U = base_full + Z
        return float((U[end] - U[ps]) / max(dMD, 1.0))

    out = dict(wid=wd.well_id, n_ev=len(ev_idx), variant=variant, dMD=dMD)

    # ---- r_hat: surface gradient along the KNOWN path -----------------------
    wc = surface.wcode[wd.well_id]
    qi = np.unique(np.concatenate(
        [[ps], ev_idx[np.linspace(0, len(ev_idx) - 1, args.n_query).astype(int)]]))
    sv = surface.predict(X[qi], Y[qi], wc, exclude_radius=args.exclude_radius)
    ok = np.isfinite(sv)
    if ok.sum() >= 2:
        mdq = MD[qi][ok]; svq = sv[ok]
        r_hat = float((svq[-1] - svq[0]) / max(mdq[-1] - mdq[0], 1.0))
    else:
        r_hat = None
    out['r_hat'] = r_hat if r_hat is not None else np.nan
    out['r_true'] = float((np.asarray(wd.tvt_true, float)[end] + Z[end]
                           - (np.asarray(wd.tvt_true, float)[ps] + Z[ps])) / max(dMD, 1.0))

    # ---- tvt_surf: absolute surface path, constant absorbed on known heel ----
    tvt_surf = None
    top = surface.predict(X[ev_idx], Y[ev_idx], wc, exclude_radius=args.exclude_radius)
    ps_top = surface.predict(np.array([X[ps]]), np.array([Y[ps]]), wc,
                             exclude_radius=args.exclude_radius)[0]
    if np.isfinite(ps_top) and np.isfinite(top).mean() > 0.5:
        c = last_tvt - (ps_top - Z[ps])
        t = top - Z[ev_idx] + c
        if not np.isfinite(t).all():
            g = np.isfinite(t)
            t = np.interp(np.arange(len(t)), np.flatnonzero(g), t[g]) if g.any() else None
        tvt_surf = t
    if tvt_surf is not None:
        out['surf_rmse'] = _rmse(tvt_surf, truth)

    # ---- A: BASELINE control (must reproduce B_sel_proj / 10.1420) ----------
    pa, la = pf_pool(hw, tw, args.n_particles, args.n_seeds, rate_mean=0.0, init_rate=None)
    pred_base, base_full = finish(pa, la)
    out['rmse_base'] = _rmse(pred_base, truth)
    out['sse_base'] = float(np.sum((pred_base - truth) ** 2))
    out['realised_base'] = realised_dip(base_full)
    # PF posterior-confidence of the BASELINE seed cloud (truth-free)
    cf_base_st, cf_base_sc = conf_features(pa, la, ev_idx, scale)
    for k, v in cf_base_sc.items():
        out['base_' + k] = v
    md_since_ps = MD[ev_idx] - MD[ps]                       # truth-free running MD

    # ---- B: DIP PRIOR, rate_mean = gain * r_hat ----------------------------
    if r_hat is None:
        out['rmse_dip'] = out['rmse_base']; out['sse_dip'] = out['sse_base']
        out['realised_dip'] = np.nan
        cf_dip_st = cf_base_st                              # fallback: dense columns
        for k, v in cf_base_sc.items():
            out['dip_' + k] = v
    else:
        cmd = args.gain * r_hat
        _ov = getattr(args, '_override', {})
        if wd.well_id in _ov:
            cmd = _ov[wd.well_id]          # truth-free gain correction: rate_mean = r_hat/gain
        pb, lb = pf_pool(hw, tw, args.n_particles, args.n_seeds,
                         rate_mean=cmd, init_rate=(r_hat if args.init_rate else None))
        pred_dip, dip_full = finish(pb, lb)
        out['rmse_dip'] = _rmse(pred_dip, truth)
        out['sse_dip'] = float(np.sum((pred_dip - truth) ** 2))
        out['realised_dip'] = realised_dip(dip_full)
        out['cmd_dip'] = cmd
        # PF posterior-confidence of the DIP seed cloud (the branch-flip signal)
        cf_dip_st, cf_dip_sc = conf_features(pb, lb, ev_idx, scale)
        for k, v in cf_dip_sc.items():
            out['dip_' + k] = v

    # ---- C: small grid around r_hat + surface ranker ------------------------
    if args.grid and r_hat is not None:
        offs = np.array([float(v) for v in args.grid_offsets.split(',')])
        cands, cmds = [], []
        for o in offs:
            # every grid member is built at the SAME n_seeds_grid so the ranker
            # compares like with like (reusing the 128-seed pred_dip for off=0
            # would make that candidate systematically smoother -> unfair).
            cmd = args.gain * (r_hat + o * SIGMA_RHAT)
            pg, lg = pf_pool(hw, tw, args.n_particles, args.n_seeds_grid,
                             rate_mean=cmd,
                             init_rate=(r_hat + o * SIGMA_RHAT) if args.init_rate else None)
            p, _ = finish(pg, lg)
            cands.append(p); cmds.append(cmd)
        cands = np.stack(cands)
        rm = np.array([_rmse(p, truth) for p in cands])           # truth: scoring only
        sse = np.array([float(np.sum((p - truth) ** 2)) for p in cands])
        out['grid_oracle_rmse'] = float(rm.min())
        out['grid_oracle_sse'] = float(sse[int(np.argmin(rm))])
        if tvt_surf is not None:
            sc = np.array([-_rmse(p, tvt_surf) for p in cands])   # inference-legal
            pick = int(np.argmax(sc))
        else:
            pick = int(np.argmin(np.abs(offs)))                   # fall back to r_hat
        out['grid_pick_rmse'] = float(rm[pick])
        out['grid_pick_sse'] = float(sse[pick])
        out['grid_pick_off'] = float(offs[pick])
    if getattr(args, 'out_npz', ''):
        out['_ids'] = ['%s_%d' % (wd.well_id, int(i)) for i in ev_idx]
        out['_pred_base'] = np.asarray(pred_base, float)
        out['_pred_dip'] = np.asarray(pred_dip if r_hat is not None else pred_base, float)
        out['_truth'] = np.asarray(truth, float)
        out['_md_since_ps'] = np.asarray(md_since_ps, float)
        for k in CONF_STATION_KEYS:
            out['_cf_base_' + k] = np.asarray(cf_base_st[k], float)
            out['_cf_dip_' + k] = np.asarray(cf_dip_st[k], float)
    return out


# ---------------------------------------------------------------------------
def report(res, args):
    import numpy as np
    res = [r for r in res if r is not None]
    n = sum(r['n_ev'] for r in res)
    print('\n' + '=' * 78)
    print('DIP PRIOR RESULTS   n_wells=%d  n_rows=%d  exclude_radius=%g  gain=%.2f'
          % (len(res), n, args.exclude_radius, args.gain))
    print('=' * 78)

    def pooled(key):
        return float(np.sqrt(sum(r['sse_' + key] for r in res) / n))

    def tail(key):
        v = [r['rmse_' + key] for r in res if r['rmse_base'] > TAIL_THRESH]
        return (float(np.mean(v)) if v else float('nan'),
                int(sum(1 for x in v if x < TAIL_THRESH)), len(v))

    for key, lab in (('base', 'BASELINE (rate_mean=0)'), ('dip', 'DIP PRIOR (rate_mean=r_hat)')):
        tm, resc, ntail = tail(key)
        n15 = sum(1 for r in res if r['rmse_' + key] > TAIL_THRESH)
        print('%-30s pooled %7.4f   tail_mean %7.3f   #>15 %3d   rescued %d/%d'
              % (lab, pooled(key), tm, n15, resc, ntail))

    if args.grid:
        g = [r for r in res if 'grid_pick_sse' in r]
        if g:
            no = sum(r['grid_oracle_sse'] for r in g)
            np_ = sum(r['grid_pick_sse'] for r in g)
            nn = sum(r['n_ev'] for r in g)
            print('%-30s pooled %7.4f  (ORACLE over grid, NOT inference-legal)'
                  % ('GRID oracle', float(np.sqrt(no / nn))))
            print('%-30s pooled %7.4f  (surface-ranked, INFERENCE LEGAL)'
                  % ('GRID picked', float(np.sqrt(np_ / nn))))

    # ---- the 2-3x question: realised vs commanded dip, NO TRUTH ------------
    rd = np.array([r['realised_dip'] for r in res if np.isfinite(r.get('realised_dip', np.nan))])
    cd = np.array([r['cmd_dip'] for r in res if 'cmd_dip' in r])
    rb = np.array([r['realised_base'] for r in res])
    rt = np.array([r['r_true'] for r in res])
    rh = np.array([r['r_hat'] for r in res])
    print('\n--- rate model diagnostics (realised vs commanded: NO TRUTH USED) ---')
    print('true dip          median %+.4f' % np.median(rt))
    print('r_hat             median %+.4f   err std vs true %.4f' % (np.median(rh), np.std(rt - rh)))
    print('ir-equivalent     baseline realised dip median %+.4f' % np.median(rb))
    if len(rd) and len(cd):
        m = np.abs(cd) > 1e-4
        if m.any():
            gains = rd[:len(cd)][m] / cd[m]
            print('GAIN realised/commanded  median %.3f  mean %.3f  (1.0 = PF obeys the prior)'
                  % (float(np.median(gains)), float(np.mean(gains))))
            print('  -> if gain<1, principled fix is rate_mean = r_hat/gain, and gain is')
            print('     measurable WITHOUT truth => calibrating it is NOT leakage.')
    print('realised(dip) err vs true: std %.4f   realised(base) err vs true: std %.4f'
          % (np.std(rt[:len(rd)] - rd) if len(rd) else np.nan, np.std(rt - rb)))

    print('\n--- per-well (sorted by baseline RMSE desc) ---')
    for r in sorted(res, key=lambda d: -d['rmse_base'])[:40]:
        s = ('%-10s base %7.3f  dip %7.3f  r_true %+.4f  r_hat %+.4f  real %+.4f'
             % (r['wid'], r['rmse_base'], r['rmse_dip'], r['r_true'], r['r_hat'],
                r.get('realised_dip', np.nan)))
        if 'grid_pick_rmse' in r:
            s += '  grid_pick %7.3f (off %+.0f)  grid_orc %7.3f' % (
                r['grid_pick_rmse'], r['grid_pick_off'], r['grid_oracle_rmse'])
        print(s)

    if args.out_json:
        with open(os.path.expanduser(args.out_json), 'w') as f:
            json.dump([{k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                        for k, v in r.items() if not k.startswith('_')} for r in res], f, indent=1)
        print('\nwrote %s' % args.out_json)
    if getattr(args, 'out_npz', ''):
        ids=[]; pb=[]; pdp=[]; tr=[]; wl=[]
        conf_keys = ['md_since_ps'] + ['cf_base_' + k for k in CONF_STATION_KEYS] \
                    + ['cf_dip_' + k for k in CONF_STATION_KEYS]
        conf_cols = {k: [] for k in conf_keys}
        have_conf = True
        for r in res:
            if r is None or '_ids' not in r: continue
            ids += list(r['_ids']); pb.append(r['_pred_base']); pdp.append(r['_pred_dip'])
            tr.append(r['_truth']); wl += [r['wid']]*len(r['_ids'])
            for k in conf_keys:
                if ('_' + k) in r:
                    conf_cols[k].append(r['_' + k])
                else:
                    have_conf = False
        arrs = dict(id=np.array(ids).astype(str), well=np.array(wl).astype(str),
            pred_base=np.concatenate(pb), pred_dip=np.concatenate(pdp), truth=np.concatenate(tr))
        if have_conf:
            for k in conf_keys:
                arrs[k] = np.concatenate(conf_cols[k])
        np.savez_compressed(os.path.expanduser(args.out_npz), **arrs)
        print('wrote npz %s (%d rows, conf=%s)' % (args.out_npz, len(ids), have_conf), flush=True)
    # ---- per-well PF-confidence scalars sidecar (json, truth-free) ----------
    if getattr(args, 'out_conf_json', ''):
        rows = []
        for r in res:
            if r is None: continue
            rows.append({k: (float(r[k]) if k in r else None)
                         for k in ('base_Neff', 'base_lik_spread', 'base_lik_gap',
                                   'dip_Neff', 'dip_lik_spread', 'dip_lik_gap')}
                        | {'wid': r['wid']})
        with open(os.path.expanduser(args.out_conf_json), 'w') as f:
            json.dump(rows, f)
        print('wrote conf-scalar json %s (%d wells)' % (args.out_conf_json, len(rows)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_wells', type=int, default=0)
    ap.add_argument('--wells', default='')
    ap.add_argument('--n_seeds', type=int, default=128)
    ap.add_argument('--n_seeds_grid', type=int, default=32)
    ap.add_argument('--n_particles', type=int, default=500)
    ap.add_argument('--marker', default='ASTNU')
    ap.add_argument('--n_query', type=int, default=25)
    ap.add_argument('--exclude_radius', type=float, default=0.0)
    ap.add_argument('--gain', type=float, default=1.0)
    ap.add_argument('--rate_override_json', default='',
                    help='JSON {wid: rate_mean} per-well override for run B (truth-free gain correction). Wells absent -> cmd=gain*r_hat (unchanged).')
    ap.add_argument('--init_rate', type=int, default=1,
                    help='1 -> also start particles at r_hat (removes the AR(1) transient)')
    ap.add_argument('--grid', type=int, default=0)
    ap.add_argument('--grid_offsets', default='-2,-1,0,1,2',
                    help='offsets in units of SIGMA_RHAT=0.0064 around r_hat')
    ap.add_argument('--jobs', type=int, default=24)
    ap.add_argument('--out_json', default='')
    ap.add_argument('--out_npz', default='')
    ap.add_argument('--out_conf_json', default='')
    args = ap.parse_args()
    args._override = {}
    if args.rate_override_json:
        args._override = {str(k): float(v) for k, v in
                          json.load(open(os.path.expanduser(args.rate_override_json))).items()}
        print('[override] loaded %d per-well rate overrides' % len(args._override), flush=True)

    t0 = time.time()
    wells = load_dataset(data_root(), 'train')
    wells = {w: d for w, d in wells.items() if d.tvt_true is not None and d.tops is not None}
    print('[load] %d wells  %.0fs' % (len(wells), time.time() - t0), flush=True)
    surface = MarkerSurface(wells, marker=args.marker)
    print('[surface] %d bins  marker=%s  %.0fs' % (len(surface.bx), args.marker,
                                                   time.time() - t0), flush=True)

    wids = sorted(wells)
    if args.wells:
        want = [w.strip() for w in args.wells.split(',') if w.strip()]
        rest = [w for w in wids if w not in want]
        wids = want + (rest[:max(0, args.n_wells - len(want))] if args.n_wells else [])
    elif args.n_wells:
        wids = wids[:args.n_wells]
    print('[run] %d wells  jobs=%d' % (len(wids), args.jobs), flush=True)

    from joblib import Parallel, delayed
    def one(wid):
        t = time.time()
        try:
            r = process_well(wells[wid], surface, args)
        except Exception as e:
            print('[ERR] %s %s' % (wid, e), flush=True)
            return None
        if r is not None:
            print('[well] %-10s base %7.3f  dip %7.3f  r_hat %+.5f  r_true %+.5f  %.0fs'
                  % (wid, r['rmse_base'], r['rmse_dip'], r['r_hat'], r['r_true'],
                     time.time() - t), flush=True)
        return r

    res = Parallel(n_jobs=args.jobs, backend='loky', verbose=0)(
        delayed(one)(w) for w in wids)
    report(res, args)
    print('\n[total] %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
