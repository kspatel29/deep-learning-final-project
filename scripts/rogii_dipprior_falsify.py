"""FALSIFIER (a): does the neighbour-marker-surface GRADIENT along the well's
known (X,Y) path predict the true sustained suffix dip better than the PF's
heel estimate `ir` (std to beat = 0.0160)?

ALGEBRA (verified elsewhere, full 773): marker_j(w,r) = TVT(w,r) + Z(w,r) + c_{w,j}
so with U := TVT + Z,  marker = U + c_w.  The per-well constant c_w CANCELS in
any difference along the path => the surface GRADIENT estimates dU/dMD directly,
with no calibration constant.  That is exactly the PF's missing `rate`.

NO LEAKAGE: the target well's own marker rows are always dropped; --exclude_radius
additionally drops every neighbour bin within R ft of the query point.
Ground truth is used ONLY to score afterwards.
"""
from __future__ import annotations
import os, sys, time, argparse
import numpy as np
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
from tvt.io import load_dataset, data_root
from scipy.spatial import cKDTree

MARKER = 'ASTNU'


def build_bins(wells, marker, cell_ft=150.0):
    """Bin (X, Y, marker_elev) by (well, cell). Every bin belongs to exactly ONE
    well so leave-one-well-out stays exact after binning."""
    xs, ys, ms, ws = [], [], [], []
    wcode = {w: i for i, w in enumerate(sorted(wells))}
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
        ws.append(np.full(int(good.sum()), wcode[wid], dtype=np.int64))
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
    return (np.array(bx), np.array(by), np.array(bm), np.array(bw), wcode)


class Surf:
    def __init__(self, bx, by, bm, bw, k=48, k_pool=512):
        self.bx, self.by, self.bm, self.bw = bx, by, bm, bw
        self.k, self.k_pool = k, k_pool
        self.tree = cKDTree(np.column_stack([bx, by]))

    def predict(self, X, Y, exclude_wcode, exclude_radius=0.0):
        Q = np.column_stack([np.asarray(X, float), np.asarray(Y, float)])
        kp = min(self.k_pool, len(self.bx))
        dist, idx = self.tree.query(Q, k=kp, workers=-1)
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


def heel_ir(hw):
    """The PF's own heel dip estimate -- copied from rogii_repro.run_particle_filter."""
    kn = hw[hw['TVT_input'].notna()]
    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values.astype(float))
    dz = np.diff(tail['Z'].values.astype(float))
    dm = np.diff(tail['MD'].values.astype(float))
    m = dm > 0
    return float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_wells', type=int, default=0)
    ap.add_argument('--marker', default=MARKER)
    ap.add_argument('--n_query', type=int, default=25)
    ap.add_argument('--radii', default='0,250,500,1000')
    a = ap.parse_args()

    t0 = time.time()
    wells = load_dataset(data_root(), 'train')
    wells = {w: d for w, d in wells.items() if d.tvt_true is not None and d.tops is not None}
    print('[load] %d train wells in %.0fs' % (len(wells), time.time() - t0), flush=True)

    bx, by, bm, bw, wcode = build_bins(wells, a.marker)
    print('[bins] %d bins from marker=%s' % (len(bx), a.marker), flush=True)
    S = Surf(bx, by, bm, bw)

    wids = sorted(wells)
    if a.n_wells:
        wids = wids[:a.n_wells]
    radii = [float(r) for r in a.radii.split(',')]

    rows = []
    for n, wid in enumerate(wids):
        wd = wells[wid]
        hw = wd.features.reset_index(drop=True)
        tvt_in = hw['TVT_input'].to_numpy(float)
        ev = np.flatnonzero(~np.isfinite(tvt_in))
        kn = np.flatnonzero(np.isfinite(tvt_in))
        if len(ev) < 50 or len(kn) < 10:
            continue
        MD = hw['MD'].to_numpy(float); Z = hw['Z'].to_numpy(float)
        X = hw['X'].to_numpy(float); Y = hw['Y'].to_numpy(float)
        U = np.asarray(wd.tvt_true, float) + Z
        ps, end = kn[-1], ev[-1]
        dMD = MD[end] - MD[ps]
        if dMD <= 1:
            continue
        r_true = (U[end] - U[ps]) / dMD          # TRUTH: scoring only
        ir = heel_ir(hw)

        qi = np.unique(np.concatenate([[ps], ev[np.linspace(0, len(ev) - 1, a.n_query).astype(int)]]))
        rec = dict(wid=wid, r_true=r_true, ir=ir, dMD=dMD, n_ev=len(ev))
        for R in radii:
            sv = S.predict(X[qi], Y[qi], wcode[wid], exclude_radius=R)
            ok = np.isfinite(sv)
            if ok.sum() < 2:
                rec['rhat_%g' % R] = np.nan
                rec['rls_%g' % R] = np.nan
                continue
            mdq = MD[qi][ok]; svq = sv[ok]
            rec['rhat_%g' % R] = (svq[-1] - svq[0]) / max(mdq[-1] - mdq[0], 1.0)
            A = np.column_stack([mdq - mdq[0], np.ones(int(ok.sum()))])
            rec['rls_%g' % R] = float(np.linalg.lstsq(A, svq, rcond=None)[0][0])
        rows.append(rec)
        if (n + 1) % 50 == 0:
            print('[%d/%d] %.0fs' % (n + 1, len(wids), time.time() - t0), flush=True)

    import pandas as pd
    df = pd.DataFrame(rows)
    out = os.path.expanduser('~/scratch/rogii/repro/dip_falsify.csv')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)

    print('\n===== FALSIFIER (a): predicting TRUE sustained dip, n=%d wells =====' % len(df))
    print('true dip: median %.4f  mean %.4f  std %.4f'
          % (df.r_true.median(), df.r_true.mean(), df.r_true.std()))

    def rep(name, est):
        m = est.notna()
        e = (df.r_true - est)[m]
        if len(e) == 0:
            print('%-18s ALL NaN' % name); return
        c = np.corrcoef(df.r_true[m], est[m])[0, 1]
        print('%-18s n=%4d  mean %+.4f  STD %.4f  p99|e| %.4f  corr %+.3f  drift@4500ft %.1f ft'
              % (name, len(e), e.mean(), e.std(), np.percentile(np.abs(e), 99), c, e.std() * 4500))

    rep('ir (heel) [BEAT]', df.ir)
    for R in radii:
        rep('rhat endpt r=%g' % R, df['rhat_%g' % R])
        rep('rls  lsq   r=%g' % R, df['rls_%g' % R])
    for R in radii:
        col = 'rls_%g' % R
        m = df[col].notna()
        if m.sum() < 20:
            continue
        best, bwt = None, None
        for wgt in np.linspace(0, 1, 21):
            e = (df.r_true - (wgt * df[col] + (1 - wgt) * df.ir))[m]
            if best is None or e.std() < best:
                best, bwt = e.std(), wgt
        print('[blend] r=%g  best w_surface=%.2f  std=%.4f  (IN-SAMPLE weight -> optimistic)'
              % (R, bwt, best))
    print('\nwrote %s   total %.0fs' % (out, time.time() - t0))


if __name__ == '__main__':
    main()
