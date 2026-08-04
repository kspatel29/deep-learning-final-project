"""Re-rank saved PF branch candidates under rival objectives (H1 vs H2).

WHAT THIS TESTS
---------------
`rogii_topk_oracle.py` established that the PF's candidate pool usually CONTAINS
a near-correct branch but the PF's own log-likelihood MIS-RANKS it (e.g. well
4c2208f5: dominant branch ll=-229.5 -> RMSE 36.06; minority branch ll=-451 ->
RMSE 7.71).  Two rival explanations:

  H1  MIS-SPECIFIED OBJECTIVE.  The information is in the well; our ruler is
      broken.  Chiefly: the Gaussian-residual score rewards parking the bit in
      geologically BORING (low-GR-variance) rock, because flat typewell GR
      predicts near-constant GR -> small residuals earned cheaply, while the
      correct branch sits in informative, high-variance rock where a 1-2 ft
      misalignment costs a huge residual.  Sub-variants: (ii) score measures
      PATH LENGTH not correctness; (iii) residuals are autocorrelated but
      treated as IID -> overconfidence; (iv) lateral facies change biases
      absolute GR but preserves SHAPE.
      => rankers B, C, D, E are H1 tests (within-well objective fixes).

  H2  MISSING INFORMATION CHANNEL.  No within-well objective can work; the
      branches are near-identical over the visible heel and diverge only in the
      hidden suffix (prefix-verified selection was an exact null: 0/72).
      Disambiguation must come from OUTSIDE the well -- the shared structural
      surface, read from neighbouring TRAIN wells.
      => ranker F is the H2 test.

If B-E rescue the tail -> H1.  If only F works -> H2.  If neither -> both wrong.
The rankers are implemented independently and are NOT tuned against the answer.

CANDIDATES
----------
Read verbatim from `topk_candidates.npz` (schema per that file's `readme`).
Per well we re-score only the PF POOL: indices 0..n_pf_cands-1, where index 0 is
the incumbent (== production B_sel_proj) and 1..n_pf_cands-1 are distinct PF
branches ordered by posterior mass.  Standalone beam candidates (index >=
n_pf_cands) are excluded so every ranker sees the identical candidate set.
The PF is NOT re-run.  `rmse` (true) is used ONLY to score after selection.

LEAKAGE PROTOCOL FOR RANKER F  -- READ THIS
-------------------------------------------
The orchestrating brief said to use "the SAME fold assignment as
rogii_repro_cv.py".  VERIFIED BY READING THAT FILE: it has NO folds.  It is a
per-well self-contained ablation (`process_well` uses only the well's own heel +
its own typewell), so there is no fold mapping to inherit.  The codebase's
canonical spatial grouping is `tvt.cv.pad_id` (sha1 of the typewell curve) as
used by `tvt.cv.group_kfold_splits` (GroupKFold over pads) and by
`tvt.prior.fit_marker_surface(..., exclude_pad=...)`.

This script therefore uses LEAVE-ONE-PAD-OUT: when scoring well i, the surface
is built only from binned points whose pad_id differs from well i's pad_id.
Well i's own rows -- and every row of any well sharing its typewell -- are
excluded from the surface. Rationale (stated so it can be challenged):
  * It is strictly leakage-free w.r.t. well i's own truth, which is the failure
    mode that would invalidate the result.
  * It matches deployment: at Kaggle test time every one of the 773 train wells
    has fully known tops, and the test well's neighbours ARE those train wells.
    Holding out additional same-fold wells would be MORE conservative than
    deployment, not less, and would understate F for the wrong reason.
  * `tvt.prior` already ships `exclude_pad` as the project's leakage boundary
    for exactly this surface; we reuse that boundary rather than invent one.
Empirically 773 wells span 752 distinct pads (739 singletons, 12 pairs, one
group of 10), so leave-one-pad-out is very close to leave-one-well-out.

WHY MARKERS AND NOT RAW TVT+Z (verified)
----------------------------------------
`marker - Z - TVT` is CONSTANT within a well to std 0.006 ft (measured on
4c2208f5 / 1b1eba53 / 86454a6f, all 6 markers).  So TVT = marker(X,Y) - Z + c
holds essentially exactly, with `c` a REGIONAL datum constant (identical across
4c2208f5 and 1b1eba53, different for 86454a6f).  Because `c` is not global,
U := TVT+Z is NOT a single cross-well surface; the marker elevations ARE (they
share the subsea Z datum).  So we krige the marker surface from other pads and
absorb `c` by calibrating on well i's OWN known heel (legal: TVT_input).

SURFACE ESTIMATOR
-----------------
`tvt.prior.fit_marker_surface` fits a global GP per exclusion set; that is one
GP fit per pad (752 fits over ~4000 points) -- infeasible here.  We use an
equivalent-in-spirit but exactly-leave-one-pad-out LOCAL estimator: bin marker
elevations by (pad, cell) once, put all bins in one KDTree, and for each query
row take the k nearest bins FROM OTHER PADS and fit a local plane (universal
kriging's linear trend, locally).  Excluding a pad is then a query-time filter,
so no refitting is needed and the leakage boundary is exact.

Usage:
  python rogii_rerank.py --npz ~/scratch/rogii/repro/topk_smoke.npz --jobs 8
  python rogii_rerank.py --npz ~/scratch/rogii/repro/topk_candidates.npz \
      --jobs 24 --out ~/scratch/rogii/repro/rerank_report.json
"""
from __future__ import annotations
import os, sys, time, json, argparse
import numpy as np

sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))

from tvt.io import load_dataset, data_root
from tvt.cv import pad_id

TAIL_THRESH = 15.0

# ---------------------------------------------------------------------------
# helpers copied VERBATIM from rogii_topk_oracle.py so that our reconstruction
# of the observation model is bit-comparable to the stored `score_gr`.
# (That comparison is the harness check: if our GR/typewell/eval-row alignment
#  were wrong, recomputed score_gr would not match the stored one.)
# ---------------------------------------------------------------------------
def _tw_arrays(tw):
    s = tw.sort_values('TVT')
    return (s['TVT'].to_numpy(float),
            s['GR'].fillna(s['GR'].mean()).to_numpy(float))


def _gr_sigma(hw, tw_tvt, tw_gr):
    kn = hw[hw['TVT_input'].notna()]
    tw_at_k = np.interp(kn['TVT_input'].to_numpy(float), tw_tvt, tw_gr)
    return float(np.clip(np.nanstd(kn['GR'].fillna(0).to_numpy(float) - tw_at_k), 10., 60.))


def _path_gr_loglik(tvt_ev, gr_ev, tw_tvt, tw_gr, gs):
    eg = np.interp(tvt_ev, tw_tvt, tw_gr)
    d = (gr_ev - eg) / gs
    return float(-0.5 * np.minimum(d * d, 600.).sum())


def _rmse(a, b):
    e = np.asarray(a, float) - np.asarray(b, float)
    return float(np.sqrt(np.mean(e * e)))


# ---------------------------------------------------------------------------
# local typewell GR variability  (the "boring rock" axis)
# ---------------------------------------------------------------------------
class LocalTWStd:
    """sigma_loc(t) = std of typewell GR within +-win_ft of TVT=t.

    Computed exactly via prefix sums over the TVT-sorted typewell, so it is a
    genuine windowed std (not a smoothed approximation).  Windows containing <2
    samples fall back to the global typewell std.
    """

    def __init__(self, tw_tvt, tw_gr, win_ft):
        self.t = tw_tvt
        self.win = float(win_ft)
        self.c1 = np.concatenate([[0.0], np.cumsum(tw_gr)])
        self.c2 = np.concatenate([[0.0], np.cumsum(tw_gr * tw_gr)])
        self.gstd = float(np.std(tw_gr)) or 1.0

    def __call__(self, q):
        q = np.asarray(q, float)
        lo = np.searchsorted(self.t, q - self.win, side='left')
        hi = np.searchsorted(self.t, q + self.win, side='right')
        n = (hi - lo).astype(float)
        s1 = self.c1[hi] - self.c1[lo]
        s2 = self.c2[hi] - self.c2[lo]
        with np.errstate(invalid='ignore', divide='ignore'):
            var = s2 / n - (s1 / n) ** 2
        var = np.where(n >= 2, var, self.gstd ** 2)
        return np.sqrt(np.maximum(var, 0.0))


# ---------------------------------------------------------------------------
# rankers  (each: candidate TVT path -> scalar score; HIGHER = better)
# ---------------------------------------------------------------------------
def _pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    da = np.sqrt((a * a).sum()); db = np.sqrt((b * b).sum())
    if da < 1e-12 or db < 1e-12:
        return 0.0
    return float((a * b).sum() / (da * db))


def _rankdata(x):
    """Average-rank transform (ties averaged), matching scipy.stats.rankdata."""
    order = np.argsort(x, kind='mergesort')
    r = np.empty(len(x), float)
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r


def score_shape_ncc(tvt, gr_ev, tw_tvt, tw_gr, **kw):
    """B: normalized cross-correlation of observed vs predicted GR along path.
    Shape-only -> invariant to any affine GR level/scale shift (tests H1-iv)."""
    return _pearson(gr_ev, np.interp(tvt, tw_tvt, tw_gr))


def score_rank_corr(tvt, gr_ev, tw_tvt, tw_gr, gr_rank=None, **kw):
    """C: Spearman correlation -> robust to ANY monotone GR distortion."""
    eg = np.interp(tvt, tw_tvt, tw_gr)
    return _pearson(gr_rank, _rankdata(eg))


def score_var_norm(tvt, gr_ev, tw_tvt, tw_gr, locstd=None, sig_lo=5.0, sig_hi=60.0,
                   mean_form=False, **kw):
    """D: the direct 'boring rock' fix.  Per-station residual normalized by the
    LOCAL typewell GR variability around the hypothesized TVT, so flat zones
    stop being cheap.  `mean_form` divides by n (see note in report: within a
    well n_ev is identical across candidates, so this cannot change argmax)."""
    eg = np.interp(tvt, tw_tvt, tw_gr)
    sig = np.clip(locstd(tvt), sig_lo, sig_hi)
    d = (gr_ev - eg) / sig
    q = np.minimum(d * d, 600.)
    return float(-0.5 * (q.mean() if mean_form else q.sum()))


def _acf_neff(r, max_lag=200, cut=0.05):
    """Effective sample size from the residual autocorrelation along the path:
    n_eff = n / (1 + 2*sum_k rho_k), summing rho_k until it drops below `cut`
    (initial-positive-sequence style truncation)."""
    n = len(r)
    if n < 8:
        return float(n)
    r = r - r.mean()
    v = float((r * r).sum())
    if v < 1e-12:
        return float(n)
    K = int(min(max_lag, n // 2))
    tot = 0.0
    for k in range(1, K + 1):
        rho = float((r[:-k] * r[k:]).sum() / v)
        if rho < cut:
            break
        tot += rho
    return float(np.clip(n / (1.0 + 2.0 * tot), 1.0, n))


def score_ess(tvt, gr_ev, tw_tvt, tw_gr, gs=None, **kw):
    """E: PF log-lik deflated by the effective sample size of its own residuals
    (tests H1-iii: correlated residuals treated as IID -> overconfidence)."""
    eg = np.interp(tvt, tw_tvt, tw_gr)
    r = gr_ev - eg
    ll = float(-0.5 * np.minimum((r / gs) ** 2, 600.).sum())
    return ll * (_acf_neff(r) / len(r))


def score_surface(tvt, tvt_surf=None, **kw):
    """F (H2): negative misfit of the candidate path to the structural surface
    interpolated from NEIGHBOURING wells on OTHER pads."""
    if tvt_surf is None:
        return np.nan
    return -_rmse(tvt, tvt_surf)


# ---------------------------------------------------------------------------
# leave-one-pad-out marker surface (local plane over k nearest other-pad bins)
# ---------------------------------------------------------------------------
class MarkerSurface:
    def __init__(self, wells, marker='ASTNU', cell_ft=150.0, k=48, k_pool=256):
        from scipy.spatial import cKDTree
        xs, ys, ms, ps = [], [], [], []
        pad_of = {w: pad_id(d) for w, d in wells.items()}
        pad_codes = {p: i for i, p in enumerate(sorted(set(pad_of.values())))}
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
            ps.append(np.full(int(good.sum()), pad_codes[pad_of[wid]], dtype=np.int64))
        x = np.concatenate(xs); y = np.concatenate(ys)
        m = np.concatenate(ms); p = np.concatenate(ps)
        # bin by (pad, cell) so every bin belongs to exactly ONE pad -> the
        # leave-one-pad-out filter stays exact after binning.
        gx = np.round(x / cell_ft).astype(np.int64)
        gy = np.round(y / cell_ft).astype(np.int64)
        key = (p * 1_000_003 + gx) * 1_000_003 + gy
        order = np.argsort(key)
        key, x, y, m, p = key[order], x[order], y[order], m[order], p[order]
        bnd = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1, [len(key)]])
        bx, by, bm, bp = [], [], [], []
        for i in range(len(bnd) - 1):
            sl = slice(bnd[i], bnd[i + 1])
            bx.append(x[sl].mean()); by.append(y[sl].mean())
            bm.append(np.median(m[sl])); bp.append(p[sl][0])
        self.bx = np.array(bx); self.by = np.array(by)
        self.bm = np.array(bm); self.bp = np.array(bp)
        self.pad_of = pad_of; self.pad_codes = pad_codes
        self.k = int(k); self.k_pool = int(k_pool)
        self.tree = cKDTree(np.column_stack([self.bx, self.by]))
        self.marker = marker

    def predict(self, X, Y, exclude_pad_code):
        """Local plane fit over the k nearest bins NOT on `exclude_pad_code`."""
        Q = np.column_stack([np.asarray(X, float), np.asarray(Y, float)])
        kp = min(self.k_pool, len(self.bx))
        _, idx = self.tree.query(Q, k=kp, workers=1)
        idx = np.atleast_2d(idx)
        out = np.full(len(Q), np.nan)
        for i in range(len(Q)):
            cand = idx[i]
            cand = cand[self.bp[cand] != exclude_pad_code]
            if len(cand) < 4:
                continue
            cand = cand[:self.k]
            px = self.bx[cand]; py = self.by[cand]; pm = self.bm[cand]
            A = np.column_stack([px - Q[i, 0], py - Q[i, 1], np.ones(len(cand))])
            try:
                coef, *_ = np.linalg.lstsq(A, pm, rcond=None)
            except Exception:
                continue
            out[i] = coef[2]  # plane evaluated AT the query point
        return out


# ---------------------------------------------------------------------------
# per-well re-scoring
# ---------------------------------------------------------------------------
RANKERS = ['pf_baseline', 'shape_ncc', 'rank_corr', 'variance_normalized',
           'variance_normalized_mean', 'gr_mean', 'ess_corrected',
           'surface_consistency', 'oracle']


def process_well(wd, rec, surface, marker, win_ft):
    hw = wd.features.copy().reset_index(drop=True)
    tw = wd.typewell.copy()
    tvt_in = hw['TVT_input'].to_numpy(float)
    ev_idx = np.flatnonzero(~np.isfinite(tvt_in))

    n_pf = int(rec['n_pf_cands'])
    pred = np.asarray(rec['pred'], float)[:n_pf]
    truth = np.asarray(rec['truth'], float)
    if pred.shape[1] != len(ev_idx) or len(truth) != len(ev_idx):
        return dict(wid=rec['wid'], error='eval-row misalignment '
                    f'pred={pred.shape[1]} truth={len(truth)} ev={len(ev_idx)}')

    tw_tvt, tw_gr = _tw_arrays(tw)
    gs = _gr_sigma(hw, tw_tvt, tw_gr)
    gr_ev = hw['GR'].interpolate(limit_direction='both').fillna(
        tw_gr.mean()).to_numpy(float)[ev_idx]
    locstd = LocalTWStd(tw_tvt, tw_gr, win_ft)
    gr_rank = _rankdata(gr_ev)

    # ---- harness check: recompute the stored score_gr -----------------------
    # NOTE ON TOLERANCE (verified, not hand-waved): the npz stores `pred` as
    # float32 but `score_gr` was computed by the generator in float64 BEFORE
    # the cast.  Recomputing from the float32 paths therefore cannot match to
    # machine precision.  Measured on 4c2208f5: float32 quantisation of `pred`
    # alone induces |delta score_gr| up to 1.6e-2 (20 random draws), while the
    # observed generator-vs-recompute gap is 4.0e-3 -- i.e. SMALLER than the
    # float32 effect, so it is fully explained by storage precision and not by
    # any misalignment.  We therefore check (a) a relative tolerance and (b)
    # the decision-relevant property: that the float32 noise does not reorder
    # the candidates (argmax preserved).
    got = np.array([_path_gr_loglik(p, gr_ev, tw_tvt, tw_gr, gs) for p in pred])
    ref = np.asarray(rec['score_gr'], float)[:n_pf]
    gr_err = float(np.max(np.abs(got - ref))) if len(ref) else 0.0
    gr_tol = max(1e-2, 1e-4 * float(np.max(np.abs(ref)))) if len(ref) else 1e-2
    # Decision equivalence, not index equivalence: PF branches are frequently
    # exact duplicates (e.g. single-branch wells store the incumbent and the
    # sole branch as the SAME path bit-for-bit, giving exactly tied scores), so
    # argmax tie-breaking is arbitrary and index disagreement there is
    # meaningless.  What must hold is that the chosen candidate is the same
    # DECISION -- verified on 9e3e364d, where the two tied paths differ by
    # 0.000e+00 ft and the RMSE impact is exactly 0.
    gr_rank_ok = True
    if len(ref):
        rm = np.asarray(rec['rmse'], float)[:n_pf]
        gr_rank_ok = bool(abs(rm[int(np.argmax(got))] - rm[int(np.argmax(ref))]) < 1e-6)

    # ---- surface (H2): candidate-independent, computed once per well --------
    tvt_surf = None
    surf_rmse = np.nan
    if surface is not None:
        pc = surface.pad_codes[surface.pad_of[rec['wid']]]
        ps = int(wd.ps_index)
        top = surface.predict(hw['X'].to_numpy(float)[ev_idx],
                              hw['Y'].to_numpy(float)[ev_idx], pc)
        ps_top = surface.predict(np.array([float(hw['X'].iloc[ps])]),
                                 np.array([float(hw['Y'].iloc[ps])]), pc)[0]
        if np.isfinite(ps_top) and np.isfinite(top).mean() > 0.5:
            z = hw['Z'].to_numpy(float)[ev_idx]
            # per-well/regional datum constant absorbed on the KNOWN heel (legal)
            c = float(hw['TVT_input'].iloc[ps]) - (ps_top - float(hw['Z'].iloc[ps]))
            t = top - z + c
            if not np.isfinite(t).all():
                t = np.interp(np.arange(len(t)), np.flatnonzero(np.isfinite(t)),
                              t[np.isfinite(t)]) if np.isfinite(t).any() else None
            tvt_surf = t
            if tvt_surf is not None:
                surf_rmse = _rmse(tvt_surf, truth)

    kw = dict(gr_ev=gr_ev, tw_tvt=tw_tvt, tw_gr=tw_gr, gs=gs, locstd=locstd,
              gr_rank=gr_rank, tvt_surf=tvt_surf)

    scores = {}
    scores['pf_baseline'] = np.asarray(rec['score_pf'], float)[:n_pf]
    scores['shape_ncc'] = np.array([score_shape_ncc(p, **kw) for p in pred])
    scores['rank_corr'] = np.array([score_rank_corr(p, **kw) for p in pred])
    scores['variance_normalized'] = np.array([score_var_norm(p, **kw) for p in pred])
    scores['variance_normalized_mean'] = np.array(
        [score_var_norm(p, mean_form=True, **kw) for p in pred])
    scores['gr_mean'] = np.array(
        [-0.5 * np.minimum(((gr_ev - np.interp(p, tw_tvt, tw_gr)) / gs) ** 2, 600.).mean()
         for p in pred])
    scores['ess_corrected'] = np.array([score_ess(p, **kw) for p in pred])
    scores['surface_consistency'] = np.array([score_surface(p, **kw) for p in pred])
    rmse = np.asarray(rec['rmse'], float)[:n_pf]
    scores['oracle'] = -rmse

    # ---- 'boring rock' diagnostic: local typewell GR variance along paths ---
    def path_var(p):
        return float(np.mean(np.clip(locstd(p), 1e-6, None) ** 2))
    orc = int(np.argmin(rmse))
    diag = dict(pf_var=path_var(pred[0]), orc_var=path_var(pred[orc]),
                pf_rmse=float(rmse[0]), orc_rmse=float(rmse[orc]), orc_idx=orc)

    return dict(wid=rec['wid'], n_pf=n_pf, n_branches=int(rec['n_branches']),
                n_ev=len(truth), rmse=rmse, scores=scores, gr_err=gr_err,
                gr_tol=gr_tol, gr_rank_ok=gr_rank_ok,
                sse=np.array([float(np.sum((p - truth) ** 2)) for p in pred]),
                surf_rmse=surf_rmse, diag=diag)


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
TAUS = {
    'shape_ncc': [0.0, 0.02, 0.05, 0.10, 0.20],
    'rank_corr': [0.0, 0.02, 0.05, 0.10, 0.20],
    'variance_normalized': [0.0, 5.0, 20.0, 50.0, 200.0],
    'variance_normalized_mean': [0.0, 0.005, 0.02, 0.05, 0.2],
    'gr_mean': [0.0, 0.005, 0.02, 0.05, 0.2],
    'ess_corrected': [0.0, 5.0, 20.0, 50.0, 200.0],
    'surface_consistency': [0.0, 1.0, 2.0, 5.0, 10.0],
}


def _select(res, ranker, tau=None):
    """Return picked candidate index per well.  tau=None -> outright argmax.
    Otherwise start from the PF's pick (0) and switch only if the challenger's
    margin over the PF's pick exceeds tau."""
    out = []
    for r in res:
        s = r['scores'][ranker]
        if not np.isfinite(s).any():
            out.append(0); continue
        s = np.where(np.isfinite(s), s, -np.inf)
        b = int(np.argmax(s))
        if tau is None:
            out.append(b)
        else:
            out.append(b if (s[b] - s[0]) > tau else 0)
    return out


def _metrics(res, picks, tail_mask):
    sse = sum(r['sse'][p] for r, p in zip(res, picks))
    n = sum(r['n_ev'] for r in res)
    pooled = float(np.sqrt(sse / n))
    tr = [r['rmse'][p] for r, p, t in zip(res, picks, tail_mask) if t]
    tail_mean = float(np.mean(tr)) if tr else float('nan')
    rescued = int(sum(1 for v in tr if v < TAIL_THRESH))
    # top-1 oracle agreement, MULTI-BRANCH wells only (single-branch wells are
    # trivially correct and would inflate every ranker identically).
    mb = [(r, p) for r, p in zip(res, picks) if r['n_branches'] >= 2]
    agree = sum(1 for r, p in mb if r['rmse'][p] <= r['rmse'].min() + 1e-6)
    top1 = float(agree / len(mb)) if mb else float('nan')
    return pooled, tail_mean, rescued, len(tr), top1, len(mb)


def report(res, out_json=None):
    gr_err = max(r['gr_err'] for r in res)
    worst = max(res, key=lambda r: r['gr_err'] - r['gr_tol'])
    n_bad = sum(1 for r in res if r['gr_err'] > r['gr_tol'])
    n_rank_bad = sum(1 for r in res if not r['gr_rank_ok'])
    print('\n=== HARNESS CHECK (reconstruct the generator\'s own score_gr) ===')
    print('  max |recomputed - stored| = %.3e   (over %d wells)' % (gr_err, len(res)))
    print('  wells exceeding per-well tol max(1e-2, 1e-4*|score_gr|): %d/%d'
          % (n_bad, len(res)))
    print('  wells where float32 noise CHANGES THE DECISION (picked RMSE): %d/%d'
          % (n_rank_bad, len(res)))
    print('  WHY NOT EXACT (verified): the npz stores `pred` as float32 while the'
          '\n  generator computed score_gr in float64 before the cast. On 4c2208f5,'
          '\n  float32 quantisation alone moves score_gr by up to 1.6e-2 while the'
          '\n  observed gap is 4.0e-3 -- the gap is SMALLER than the storage effect,'
          '\n  so it is precision, not misalignment.')
    ok = (n_bad == 0 and n_rank_bad == 0)
    print('  VERDICT: %s' % ('MATCH (to float32 storage precision, ordering preserved)'
                             ' -- GR/typewell/eval-row alignment reproduces the'
                             ' generator.' if ok else
                             '*** MISMATCH beyond float32 precision on %d well(s)'
                             ' (worst: %s) -- INVESTIGATE ***'
                             % (max(n_bad, n_rank_bad), worst['wid'])))
    base = np.array([r['rmse'][0] for r in res])
    tail_mask = base > TAIL_THRESH
    n_tail = int(tail_mask.sum())
    print('\nwells=%d  eval_rows=%d  tail(base>%.0f)=%d  multi-branch=%d'
          % (len(res), sum(r['n_ev'] for r in res), TAIL_THRESH, n_tail,
             sum(1 for r in res if r['n_branches'] >= 2)))

    sr = np.array([r['surf_rmse'] for r in res], float)
    if np.isfinite(sr).any():
        print('\n=== H2 SIDE-FACT: the surface used as a STANDALONE predictor ===')
        print('  (not a ranker -- how good is the neighbour-derived surface itself?)')
        print('  wells with usable surface: %d/%d' % (int(np.isfinite(sr).sum()), len(sr)))
        print('  surface-alone per-well RMSE: median=%.2f  mean=%.2f  p90=%.2f'
              % (np.nanmedian(sr), np.nanmean(sr), np.nanpercentile(sr, 90)))

    print('\n=== RANKER COMPARISON (outright argmax over the PF pool) ===')
    print('%-26s %8s %10s %12s %14s' %
          ('ranker', 'pooled', 'tailMean', 'rescued<15', 'top1-vs-oracle'))
    rows = {}
    for rk in RANKERS:
        p, tm, resc, nt, t1, nmb = _metrics(res, _select(res, rk), tail_mask)
        rows[rk] = dict(pooled=p, tail_mean=tm, rescued=resc, n_tail=nt, top1=t1)
        print('%-26s %8.4f %10.2f %9d/%-3d %10.1f%% (n=%d)'
              % (rk, p, tm, resc, nt, 100 * t1, nmb))
    print('\n  pf_baseline is the CONTROL: it must reproduce the production'
          ' B_sel_proj pooled RMSE (10.1420 on the full 773).')
    print('  oracle is an UPPER BOUND (picks min true RMSE), context only.')
    print('  NOTE (verified, not a bug): within a well every candidate spans the'
          '\n  SAME n_ev rows, so sum-form and mean-form of an identical'
          ' per-station\n  score are related by a constant factor and are'
          ' PROVABLY identical under\n  argmax. `variance_normalized_mean` /'
          ' `gr_mean` therefore CANNOT differ from\n  their sum forms in'
          ' selection. Hypothesis H1-(ii) (score = path length) is'
          '\n  NOT testable by re-ranking a fixed candidate set; it would need a'
          '\n  per-station analysis. Reported anyway for transparency.')

    print('\n=== CONSERVATIVE COMBINATION: switch off the PF pick only if margin > tau ===')
    print('%-26s %8s %8s %10s %12s %8s' %
          ('ranker', 'tau', 'pooled', 'tailMean', 'rescued<15', 'switched'))
    for rk in RANKERS:
        if rk not in TAUS:
            continue
        for tau in TAUS[rk]:
            picks = _select(res, rk, tau=tau)
            p, tm, resc, nt, t1, _ = _metrics(res, picks, tail_mask)
            nsw = sum(1 for x in picks if x != 0)
            print('%-26s %8.3f %8.4f %10.2f %9d/%-3d %8d'
                  % (rk, tau, p, tm, resc, nt, nsw))

    # ---- per-well tail detail ----------------------------------------------
    tw_res = [r for r, t in zip(res, tail_mask) if t]
    if tw_res:
        show = [rk for rk in RANKERS if rk not in
                ('variance_normalized_mean', 'gr_mean')]
        picks = {rk: dict(zip([r['wid'] for r in res], _select(res, rk))) for rk in show}
        print('\n=== PER-WELL TAIL DETAIL (RMSE of each ranker\'s pick) ===')
        hdr = '%-10s %6s %5s' % ('well', 'base', 'nBr')
        for rk in show:
            hdr += ' %>8s'.replace('>', '') % rk[:8]
        print(hdr)
        for r in sorted(tw_res, key=lambda r: -r['rmse'][0]):
            line = '%-10s %6.2f %5d' % (r['wid'], r['rmse'][0], r['n_branches'])
            for rk in show:
                line += ' %8.2f' % r['rmse'][picks[rk][r['wid']]]
            print(line)

    # ---- the mechanism test -------------------------------------------------
    print('\n=== MECHANISM TEST: does the PF prefer BORING rock? (tail wells) ===')
    print('  H1 predicts the PF-preferred branch sits in systematically LOWER'
          ' local\n  typewell GR variance than the oracle-best branch.')
    d = [r['diag'] for r, t in zip(res, tail_mask) if t and r['diag']['orc_idx'] != 0]
    if len(d) < 3:
        print('  n=%d tail wells where the oracle disagrees with the PF -- too few'
              ' to test.' % len(d))
    else:
        pf = np.array([x['pf_var'] for x in d])
        oc = np.array([x['orc_var'] for x in d])
        lr = np.log(pf / oc)
        frac = float(np.mean(pf < oc))
        dz = float(lr.mean() / (lr.std(ddof=1) or 1e-9))
        print('  n = %d tail wells where oracle-best != PF pick' % len(d))
        print('  local typewell GR VARIANCE along path:')
        print('    PF-preferred    : median=%10.1f  mean=%10.1f' % (np.median(pf), pf.mean()))
        print('    oracle-best     : median=%10.1f  mean=%10.1f' % (np.median(oc), oc.mean()))
        print('    median ratio PF/oracle = %.3f  (H1 predicts < 1)' % np.median(pf / oc))
        print('    P(PF var < oracle var) = %.3f  (H1 predicts > 0.5)' % frac)
        print("    paired effect size on log-ratio: Cohen's dz = %+.3f"
              '  (H1 predicts < 0)' % dz)
        try:
            from scipy.stats import wilcoxon
            st, pv = wilcoxon(pf, oc)
            print('    Wilcoxon signed-rank (paired): stat=%.1f  p=%.3g' % (st, pv))
        except Exception as e:
            print('    (wilcoxon unavailable: %s)' % e)
        print('  READ: ratio<1 & dz<0 & p small => H1 mechanism SUPPORTED.'
              '\n        ratio~1 or dz>0        => H1 boring-rock mechanism REFUTED'
              ' (the PF\n                                  is wrong for some other reason).')

    if out_json:
        json.dump(dict(rows=rows, n_tail=n_tail, n_wells=len(res), gr_err=gr_err),
                  open(os.path.expanduser(out_json), 'w'), indent=2)
        print('\nwrote', out_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', default='~/scratch/rogii/repro/topk_candidates.npz')
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--marker', default='ASTNU',
                    help='marker for the H2 surface (ASTNU/ASTNL/EGFDU/BUDA have '
                         'full 773-well coverage; ANCC has 766)')
    ap.add_argument('--cell_ft', type=float, default=150.0)
    ap.add_argument('--knn', type=int, default=48)
    ap.add_argument('--win_ft', type=float, default=10.0,
                    help='half-window (ft) for local typewell GR variability')
    ap.add_argument('--no_surface', action='store_true')
    ap.add_argument('--wells', default='', help='comma-separated subset (smoke test)')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    p = os.path.expanduser(args.npz)
    print('loading candidates:', p, flush=True)
    d = np.load(p, allow_pickle=True)
    wids = [str(w) for w in d['wids']]
    recs = []
    for i, w in enumerate(wids):
        recs.append(dict(wid=w, truth=d['truth'][i], pred=d['pred'][i],
                         score_pf=d['score_pf'][i], score_gr=d['score_gr'][i],
                         rmse=d['rmse'][i], n_pf_cands=d['n_pf_cands'][i],
                         n_branches=d['n_branches'][i]))
    print('candidates for %d wells' % len(recs), flush=True)

    if args.wells:
        keep = set(args.wells.split(','))
        recs = [r for r in recs if r['wid'] in keep]
        print('subset -> %d wells' % len(recs), flush=True)

    t0 = time.time()
    ds = load_dataset(data_root(), 'train')
    print('loaded %d wells in %.1fs' % (len(ds), time.time() - t0), flush=True)

    surface = None
    if not args.no_surface:
        t0 = time.time()
        # surface is built from ALL wells; the leave-one-pad-out filter is
        # applied at QUERY time (see MarkerSurface.predict).
        surface = MarkerSurface(ds, marker=args.marker, cell_ft=args.cell_ft, k=args.knn)
        print('marker surface [%s]: %d bins over %d pads, built in %.1fs'
              % (args.marker, len(surface.bx), len(set(surface.bp.tolist())),
                 time.time() - t0), flush=True)

    from joblib import Parallel, delayed
    t0 = time.time()
    res = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(process_well)(ds[r['wid']], r, surface, args.marker, args.win_ft)
        for r in recs)
    errs = [r for r in res if 'error' in r]
    for e in errs:
        print('WELL ERROR', e['wid'], e['error'], flush=True)
    res = [r for r in res if 'error' not in r]
    print('re-scored %d wells in %.1fs' % (len(res), time.time() - t0), flush=True)
    report(res, args.out or None)


if __name__ == '__main__':
    main()
