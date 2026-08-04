#!/usr/bin/env python
"""EXACT GRID-HMM FIXED-INTERVAL SMOOTHER for TVT  (filter vs smoother A/B).

=== WHY ====================================================================
V2 (verified by reading src/tvt/rogii_repro.py, inside the forward loop):
    res[i] = float(np.dot(w, pos - z_v[i]))
At that instant `w` has absorbed GR from stations 1..i ONLY, and res[i] is never
revisited => the incumbent emits E[U_i | y_{1:i}], a FILTERED mean.  Every GR
sample at stations > i is discarded when forming station i's answer.  All data
is available offline => the correct estimator is the SMOOTHED mean
E[U_i | y_{1:T}].  This script builds the smallest model that can compute that
EXACTLY (no particles, no Monte-Carlo noise) and A/Bs filter vs smoother inside
the IDENTICAL model with the IDENTICAL emission.

=== STATE (2-D, and it has to be) ==========================================
The PF's dynamics are
    rate_i = rm + MOM*(rate_{i-1} - rm) + VN*eps      MOM=0.998, VN=0.002
    pos_i  = pos_{i-1} + rate_i*dMD + PN*eps          PN=0.005
`rate` is a slowly-varying LATENT with an AR(1) time constant 1/(1-MOM) = 500
stations.  A 1-D chain in position alone is therefore NOT Markov: it would make
successive dU increments independent and destroy exactly the physics that makes
this problem solvable ("near-constant dip").  So the state is 2-D:

    R = U - ref(MD)      level residual  [ft]     (U = TVT + Z)
    q = rate - rbar(MD)  dip residual    [ft/ft]

`ref` is a DEAD-RECKONING FRAME: ref(MD) = U_ps + int(rbar dMD), anchored at the
PS where U is OBSERVED (V4) so ref(PS) = U_ps EXACTLY and R(PS) = 0 EXACTLY.
The frame is a pure coordinate choice -- it cannot change the model, only the
discretisation.  M1-vs-M2 below is an internal check that it indeed does not.

=== THE GRID TRICK (this is why the smoother is exact and cheap) ============
Measured from the data: dMD == 1.000 ft at EVERY station of EVERY well (probed,
28/28 smoke wells, min==max==median==1.00).  Blocks of L stations therefore span
exactly L ft.  Choose

    h_q = 2 * h_R / L

and the per-block half-drift of q-bin j is  q_j*(L/2)/h_R = j bins  EXACTLY.
Every drift shift is an INTEGER ROLL => ZERO interpolation diffusion.  (A naive
fractional-interp shift injects f(1-f)h^2 of spurious variance per step; over a
4500-station suffix that is ~4 ft of bogus posterior width -- enough to mask the
very effect we are trying to measure.  This grid removes it identically.)

Per block (Strang splitting, which makes the drift mean EXACT):
    1. shift R by q_start*(L/2)          [integer roll]
    2. AR(1) rate transition over L steps [M x M matmul, exact bin integration]
    3. shift R by q_end*(L/2)            [integer roll]
    4. Gaussian blur in R by sd sqrt(Var[S | rate_start, rate_end])  [PHYSICAL:
       the within-block wander of the rate path; the PF has it too]
    5. multiply by the block emission (product of the L per-station GR liks)
Steps 1+3 give E[dR] = (q_start+q_end)/2 * L, which is the EXACT conditional
mean of the integrated OU process -- verified numerically at startup (--selftest
prints the exact regression coefficients; they must equal L/2, L/2).

=== EMISSION ===============================================================
COPIED from rogii_repro.run_particle_filter (gs from the heel, the same
np.interp into the typewell, the same -0.5*min(d^2,600) cap).  Not reimplemented
and not modified => this is a clean A/B of INFERENCE, not of the observation
model.  src/tvt/rogii_repro.py is IMPORTED, NEVER TOUCHED (jobs 5516369/5516548/
5516549 re-import it in their loky workers).

=== MODEL VARIANTS (the 2x2 the brief asks for) ============================
  rm = the AR(1) rate reversion target, in ABSOLUTE rate space.
  M0  frame=ir   rm=0      -> the INCUMBENT'S OWN MODEL. Sanity gate: its
                              FILTERED output must land in the PF's ballpark.
  M1  frame=surf rm=r_surf -> V5 dip prior + residual reparam.
  M2  frame=ir   rm=r_surf -> dip prior ONLY. M2 ~= M1 proves the frame is inert.
  M3  frame=surf rm=0      -> reparam ONLY.   M3 ~= M0 proves the same.
Each is reported FILTERED and SMOOTHED, x {raw, +projection}.

=== INTEGRITY ==============================================================
No truth anywhere except final scoring.  The surface is kriged from OTHER wells
only (leave-one-well-out + --exclude_radius, default 500).  The target well's own
markers/TVT are never read.  ref is anchored on the well's OWN visible heel,
which is given at inference.
"""
from __future__ import annotations
import os, sys, time, argparse
import numpy as np
from scipy.special import erf
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R
from rogii_dipprior import MarkerSurface

# PF dynamics constants -- COPIED from R.run_particle_filter so the comparison is
# apples-to-apples.  Do not "improve" these: they define the incumbent's physics.
MOM = 0.998; VN = 0.002; PN = 0.005
INIT_POS_SD = 4.5      # PF: pos  = ls + 4.5*randn
INIT_RATE_SD = 0.01    # PF: rate = ir + 0.01*randn

TAIL_WELLS = ['5f4d2a52', '81bf5923', '4caa7289', 'ab112491', 'bb682ebd',
              '11d0f5ac', '8612b37f', 'd924e971', '05a0ee4d']
TAIL_THRESH = 15.0


# ===========================================================================
# exact moments of the integrated OU process over L steps (dMD = 1 ft)
# ===========================================================================
def ou_block_moments(L, mom=MOM, vn=VN, pn=PN):
    """Exact linear-Gaussian moments of
         n_k = mom*n_{k-1} + vn*eps_k      (rate deviation from its mean path)
         S   = sum_{k=1..L} n_k * 1ft      (its contribution to dR)
    Returns (Vs, Vn, C, coef_r0, coef_rL, var_cond) where
      E[S | r0, rL] = coef_r0*r0 + coef_rL*rL   (in deviation coords) and
      Var[S | r0, rL] = var_cond (+ PN^2*L of position noise).
    Used to (a) VERIFY that the Strang splitting reproduces coef_r0=coef_rL=L/2
    and (b) size the physical within-block blur.
    """
    Vn = 0.0; Vs = 0.0; C = 0.0        # Var[n_k], Var[S_k], Cov[S_k, n_k]
    a = 1.0                            # dE[n_k]/dr0
    sa = 0.0                           # dE[S_k]/dr0
    for _ in range(int(L)):
        C_sn = mom * C                 # Cov[S_{k-1}, n_k]
        Vn_new = mom * mom * Vn + vn * vn
        Vs = Vs + 2.0 * C_sn + Vn_new  # S_k = S_{k-1} + n_k
        C = C_sn + Vn_new
        Vn = Vn_new
        a = mom * a
        sa = sa + a
    b = C / Vn                         # dE[S]/dn_L
    coef_rL = b
    coef_r0 = sa - b * a               # a == mom^L
    var_cond = Vs - C * C / Vn + pn * pn * L
    return Vs, Vn, C, coef_r0, coef_rL, var_cond


# ===========================================================================
# grid operators
# ===========================================================================
def shift2d(a, s):
    """result[r, m] = a[r - s[m], m], zero outside.  s in BINS (float)."""
    N = a.shape[0]
    k = np.floor(s).astype(np.int64)
    f = (s - k)
    r = np.arange(N)[:, None]
    out = np.zeros_like(a)
    for w, off in ((1.0 - f, 0), (f, 1)):
        if not np.any(w > 0):
            continue
        idx = r - k[None, :] - off
        ok = (idx >= 0) & (idx < N)
        g = np.take_along_axis(a, np.clip(idx, 0, N - 1), axis=0)
        out += w[None, :] * np.where(ok, g, 0.0)
    return out


def shift2d_adj(y, s):
    """Exact transpose of shift2d: adj[r,m] = (1-f)*y[r+k,m] + f*y[r+k+1,m]."""
    N = y.shape[0]
    k = np.floor(s).astype(np.int64)
    f = (s - k)
    r = np.arange(N)[:, None]
    out = np.zeros_like(y)
    for w, off in ((1.0 - f, 0), (f, 1)):
        if not np.any(w > 0):
            continue
        idx = r + k[None, :] + off
        ok = (idx >= 0) & (idx < N)
        g = np.take_along_axis(y, np.clip(idx, 0, N - 1), axis=0)
        out += w[None, :] * np.where(ok, g, 0.0)
    return out


def rate_kernel(q_edges, q_ctr, A_coef, c, s):
    """K[m, m'] = P(q_end in bin m' | q_start = q_ctr[m]) by EXACT bin integration
    of N(A_coef*q_m + c, s^2).  Bin integration (not point sampling) is what makes
    the discretisation mean-preserving."""
    mu = A_coef * q_ctr + c
    z = (q_edges[None, :] - mu[:, None]) / (s * np.sqrt(2.0))
    cdf = 0.5 * (1.0 + erf(z))
    K = np.maximum(np.diff(cdf, axis=1), 0.0)
    K /= np.maximum(K.sum(1, keepdims=True), 1e-300)
    return K


def _norm(a):
    s = a.sum()
    return a / s if s > 0 else np.full_like(a, 1.0 / a.size)


class GridHMM:
    def __init__(self, h_r=0.1, r_max=200.0, h_q=0.005, q_max=0.15, L=40):
        self.h_r = float(h_r); self.h_q = float(h_q); self.L = int(L)
        n_r = int(round(2 * r_max / h_r)) + 1
        self.R = (np.arange(n_r) - (n_r - 1) // 2) * h_r
        n_q = int(round(2 * q_max / h_q)) + 1
        self.q = (np.arange(n_q) - (n_q - 1) // 2) * h_q
        self.q_edges = np.concatenate([[self.q[0] - h_q / 2], self.q + h_q / 2])
        self.n_r, self.n_q = n_r, n_q
        # the grid trick: the half-drift of q-bin j must be an integer #bins
        self.frac = abs(self.h_q * (self.L / 2.0) / self.h_r - round(self.h_q * (self.L / 2.0) / self.h_r))

    def _trans(self, dmd, rbar_b, rbar_next, rm_b):
        """Block transition operators for a step of dmd ft (dMD=1ft/station)."""
        n = int(round(dmd))
        s_half = self.q * (dmd / 2.0) / self.h_r      # bins; integer when dmd==L
        A = MOM ** n
        s = VN * np.sqrt((1.0 - MOM ** (2 * n)) / (1.0 - MOM ** 2))
        # q_end = A*q_start + c.  c simultaneously (a) applies the reversion
        # target rm in ABSOLUTE rate space and (b) re-registers the moving frame:
        #   q_end = rate_end - rbar_next
        #         = rm(1-A) + A*(q_start + rbar_b) - rbar_next
        c = rm_b * (1.0 - A) + A * rbar_b - rbar_next
        K = rate_kernel(self.q_edges, self.q, A, c, s)
        vc = ou_block_moments(n)[5]
        return s_half, K, np.sqrt(max(vc, 1e-12)) / self.h_r

    def fwd(self, a, op):
        s_half, K, bb = op
        t = shift2d(a, s_half)
        t = t @ K
        t = shift2d(t, s_half)
        return gaussian_filter1d(t, bb, axis=0, mode='constant', truncate=4.0)

    def adj(self, y, op):
        s_half, K, bb = op
        t = gaussian_filter1d(y, bb, axis=0, mode='constant', truncate=4.0)
        t = shift2d_adj(t, s_half)
        t = t @ K.T
        return shift2d_adj(t, s_half)


def selftest(T_ref=4531, L_use=40):
    """Assert the things that can silently invalidate the headline number.

    (1) ADJOINTNESS.  The smoother is only a smoother if the backward operator is
        the EXACT transpose of the forward one.  If this fails, beta is not
        p(y_{i+1:T} | x_i) and every "smoothed" number is meaningless.
    (2) The exact conditional mean of the integrated OU process, validated
        against MONTE CARLO (not just against my own algebra).
    (3) The SYMMETRIC STRANG APPROXIMATION, budgeted IN FEET.
        Exact:  E[S | r0, rL] = c0*r0 + (c0+1)*rL   (the +1 is structural: the PF
        does `rate` update THEN `pos += rate*dMD`, a right-Riemann sum, so the
        drift is skewed by exactly half a station).  We use the SYMMETRIC split
        (L/2, L/2) because it makes every shift an exact integer bin roll.  The
        price is 0.5*(rL - r0) of drift per block: ZERO-MEAN, sd = 0.5*VN*sqrt(L)
        per block, accumulating to 0.5*VN*sqrt(T) ft over the suffix
        -- INDEPENDENT OF L, and ~0.067 ft at T=4531.
        The alternative (exact asymmetric halves) forces a FRACTIONAL interp
        shift, which injects f(1-f)*h_R^2 of spurious variance per shift = 0.33
        to 0.65 ft over the suffix -- 5-10x WORSE than the error it would fix.
        So the symmetric split is not a shortcut; it is the better estimator.
    (4) The bin-integrated rate kernel preserves the AR(1) mean.
    (5) The grid trick actually holds (h_q == 2*h_R/L => integer rolls).
    """
    ok = True
    H = GridHMM(h_r=0.5, r_max=20.0, h_q=0.01, q_max=0.1, L=40)
    op = H._trans(40.0, 0.02, 0.02, 0.0)
    rng = np.random.default_rng(0)
    x = rng.random((H.n_r, H.n_q)); y = rng.random((H.n_r, H.n_q))
    lhs = float((H.fwd(x, op) * y).sum()); rhs = float((x * H.adj(y, op)).sum())
    rel = abs(lhs - rhs) / max(abs(lhs), 1e-30)
    ok &= rel < 1e-9
    print('[selftest] (1) adjoint <Tx,y> vs <x,T*y>: rel=%.3e  %s'
          % (rel, 'OK' if rel < 1e-9 else 'FAIL'))

    # (2) validate ou_block_moments against Monte Carlo
    L = 40; n = 200000
    g = np.random.default_rng(1)
    nk = np.zeros(n); S = np.zeros(n)
    r0 = g.standard_normal(n) * 0.02
    nk += r0
    for _ in range(L):
        nk = MOM * nk + VN * g.standard_normal(n)
        S = S + nk
    A = np.column_stack([r0, nk, np.ones(n)])
    coef, *_ = np.linalg.lstsq(A, S, rcond=None)
    resid_sd = float(np.std(S - A @ coef))
    c0, cL, vc = ou_block_moments(L)[3:6]
    e1 = abs(coef[0] - c0); e2 = abs(coef[1] - cL)
    e3 = abs(resid_sd - np.sqrt(vc - PN * PN * L))
    print('[selftest] (2) MC vs analytic (L=40, n=%d):  c_r0 %.4f vs %.4f | c_rL %.4f vs %.4f'
          ' | sd_cond %.5f vs %.5f' % (n, coef[0], c0, coef[1], cL, resid_sd,
                                       np.sqrt(vc - PN * PN * L)))
    ok &= (e1 < 0.05 and e2 < 0.05 and e3 < 2e-3)
    print('[selftest]     %s' % ('OK' if (e1 < 0.05 and e2 < 0.05 and e3 < 2e-3) else 'FAIL'))

    # (3) Strang budget IN FEET
    print('[selftest] (3) structural: c_rL - c_r0 = %.6f (exact value is 1.0)' % (cL - c0))
    ok &= abs((cL - c0) - 1.0) < 1e-6
    for Lx in sorted({20, 40, 80, int(L_use)}):
        cc0, ccL, _ = ou_block_moments(Lx)[3:6]
        acc = 0.5 * VN * np.sqrt(T_ref)                       # zero-mean, ~indep of L
        gain = abs(cc0 + ccL - Lx) / Lx * 70.0                # drift-gain err on a 70ft drift
        used = (Lx == int(L_use))
        print('[selftest]     L=%3d%s: symmetric-Strang accumulated err = %.4f ft (zero-mean);'
              '  drift-gain err = %.4f ft' % (Lx, ' <-USED' if used else '       ', acc, gain))
        if used:                       # only the CONFIGURED block size must pass
            ok &= (acc < 0.15 and gain < 0.10)

    # (4) kernel mean preservation
    H2 = GridHMM()
    K = rate_kernel(H2.q_edges, H2.q, MOM ** 40, 0.0, VN * np.sqrt(40))
    j = int(np.argmin(abs(H2.q - 0.03)))
    m_out = float((K[j] * H2.q).sum()); m_exp = (MOM ** 40) * H2.q[j]
    print('[selftest] (4) kernel mean: in=%.5f -> out=%.5f expected=%.5f err=%.2e'
          % (H2.q[j], m_out, m_exp, abs(m_out - m_exp)))
    ok &= abs(m_out - m_exp) < 1e-4

    # (5) the grid trick
    print('[selftest] (5) grid trick: half-drift fractional part = %.3e '
          '(must be 0 => integer rolls => ZERO interp diffusion)' % H2.frac)
    ok &= H2.frac < 1e-12
    print('[selftest] %s' % ('ALL OK' if ok else '*** FAIL -- DO NOT TRUST NUMBERS ***'))
    return ok


# ===========================================================================
# per-well pieces
# ===========================================================================
def heel_stats(hw, tw_tvt, tw_gr):
    """gs and ir -- COPIED VERBATIM from R.run_particle_filter so the emission
    scale and the heel dip estimate are identical to the incumbent's."""
    kn = hw[hw['TVT_input'].notna()]
    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))
    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values)
    dz = np.diff(tail['Z'].values)
    dm = np.diff(tail['MD'].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    return gs, ir


def surf_u(wd, surface, X, Y, Z, ev_idx, ps, last_tvt, r_excl):
    """Heel-anchored surface U along the KNOWN trajectory.  Identical to
    scripts/rogii_surfshape.py::_surf_u.  The per-well marker constant c_w
    cancels exactly (u = top_i - top_ps + U_ps), and the target well's own
    markers are excluded (leave-one-well-out + exclude_radius)."""
    wc = surface.wcode[wd.well_id]
    top = surface.predict(X[ev_idx], Y[ev_idx], wc, exclude_radius=r_excl)
    ps_top = surface.predict(np.array([X[ps]]), np.array([Y[ps]]), wc,
                             exclude_radius=r_excl)[0]
    if not (np.isfinite(ps_top) and np.isfinite(top).mean() > 0.5):
        return None
    u = top + (last_tvt - (ps_top - Z[ps]))
    if not np.isfinite(u).all():
        g = np.isfinite(u)
        if g.sum() < 2:
            return None
        u = np.interp(np.arange(len(u)), np.flatnonzero(g), u[g])
    return u


def surf_dip(su, md_v, smooth_ft=200.0):
    """Per-station dU_surf/dMD, smoothed over `smooth_ft` of MD.  V5 measured the
    surface GRADIENT error at std 0.0064 / corr 0.983 (n=773) -- 2.5x tighter than
    the heel estimate `ir` and FLAT under spatial exclusion.  Smoothing is free:
    the frame's exact shape is immaterial (it is a coordinate choice), it only
    needs to be smooth enough that the residual dip q stays on the grid."""
    g = np.gradient(su, md_v)
    n = int(smooth_ft) | 1
    return uniform_filter1d(g, min(n, max(3, len(g) // 2 * 2 - 1)), mode='nearest')


def solve_well(H, md_v, z_v, gr_v, tw_tvt, tw_gr, gs, U_ps, md_ps, ir,
               gbar_b, rm_b, blocks, want_mode=False, want_rate=False):
    """EXACT forward-backward on the (R, q) grid.

    Returns dict with per-station U estimates:
      'filt'   E[U_i | y_{1:b(i)}]  -- block-causal filter (<= L ft of lookahead,
                                        which is CONSERVATIVE for the A/B: it can
                                        only make the filter look BETTER)
      'smooth' E[U_i | y_{1:T}]     -- the fixed-interval smoother
      'mode'   argmax of the smoothed R-marginal (to re-confirm V1: mean > mode)
    """
    T = len(md_v); B = len(blocks)
    ctr = np.array([md_v[i0:i1].mean() for i0, i1 in blocks])
    bnd = np.array([0.5 * (md_v[blocks[b][1] - 1] + md_v[blocks[b + 1][0]])
                    for b in range(B - 1)])

    # ---- the frame: ref(MD) = U_ps + int(gbar dMD), gbar piecewise-const/block
    ref_ctr = np.empty(B)
    ref_ctr[0] = U_ps + gbar_b[0] * (ctr[0] - md_ps)
    for b in range(1, B):
        ref_ctr[b] = (ref_ctr[b - 1] + gbar_b[b - 1] * (bnd[b - 1] - ctr[b - 1])
                      + gbar_b[b] * (ctr[b] - bnd[b - 1]))
    ref = np.empty(T)
    for b, (i0, i1) in enumerate(blocks):
        ref[i0:i1] = ref_ctr[b] + gbar_b[b] * (md_v[i0:i1] - ctr[b])

    # ---- emissions (COPIED emission from R.run_particle_filter) -------------
    E = np.empty((B, H.n_r))
    for b, (i0, i1) in enumerate(blocks):
        lg = np.zeros(H.n_r)
        for i in range(i0, i1):
            eg = np.interp(H.R + (ref[i] - z_v[i]), tw_tvt, tw_gr)
            d = (gr_v[i] - eg) / gs
            lg -= 0.5 * np.minimum(d * d, 600.)
        E[b] = np.exp(lg - lg.max())

    # ---- transition operators ---------------------------------------------
    ops = []
    op0 = H._trans(ctr[0] - md_ps, gbar_b[0], gbar_b[0], rm_b[0])
    for b in range(B - 1):
        dmd = ctr[b + 1] - ctr[b]
        s_half, K, bb = H._trans(dmd, gbar_b[b], gbar_b[b + 1], rm_b[b])
        # common (q-independent) shift correcting Strang's symmetric halves
        # against the frame's true kink position.  Exactly 0 for full blocks.
        s0 = ((dmd / 2.0) * (gbar_b[b] + gbar_b[b + 1])
              - (ref_ctr[b + 1] - ref_ctr[b])) / H.h_r
        ops.append((s_half, K, bb, s0))

    def fwd(a, op):
        if len(op) == 3:
            return H.fwd(a, op)
        s_half, K, bb, s0 = op
        t = shift2d(a, s_half)
        t = t @ K
        t = shift2d(t, s_half + s0)
        return gaussian_filter1d(t, bb, axis=0, mode='constant', truncate=4.0)

    def adj(y, op):
        if len(op) == 3:
            return H.adj(y, op)
        s_half, K, bb, s0 = op
        t = gaussian_filter1d(y, bb, axis=0, mode='constant', truncate=4.0)
        t = shift2d_adj(t, s_half + s0)
        t = t @ K.T
        return shift2d_adj(t, s_half)

    # ---- initial condition: U(PS) is OBSERVED (V4) => R(PS) = 0 EXACTLY.
    # PF-matched widths (pos: 4.5 ft, rate: ir +- 0.01) so the A/B is clean.
    pr = np.exp(-0.5 * (H.R / INIT_POS_SD) ** 2)
    pq = np.exp(-0.5 * ((H.q - (ir - gbar_b[0])) / INIT_RATE_SD) ** 2)
    a = _norm(np.outer(pr, pq))

    alpha = np.empty((B, H.n_r, H.n_q), dtype=np.float32)
    a = fwd(a, op0); a = _norm(a * E[0][:, None]); alpha[0] = a
    for b in range(1, B):
        a = fwd(a, ops[b - 1]); a = _norm(a * E[b][:, None]); alpha[b] = a

    mR_f = np.array([float((alpha[b].sum(1) * H.R).sum() / max(alpha[b].sum(), 1e-300))
                     for b in range(B)])
    rate_mean_f = np.zeros(B); rate_sd_f = np.zeros(B); edge_q = 0.0
    if want_rate:
        for b in range(B):
            gq = alpha[b].sum(0).astype(np.float64)
            gq = gq / max(gq.sum(), 1e-300)
            # q is the dip RESIDUAL; the absolute rate is q + the frame dip
            mq = float((gq * H.q).sum())
            rate_mean_f[b] = mq + gbar_b[b]
            rate_sd_f[b] = float(np.sqrt(max((gq * (H.q - mq) ** 2).sum(), 0.0)))
            edge_q += float(gq[:2].sum() + gq[-2:].sum())
        edge_q /= B

    beta = np.ones((H.n_r, H.n_q))
    gam = np.empty((B, H.n_r))
    g = alpha[B - 1].sum(1); gam[B - 1] = g / max(g.sum(), 1e-300)
    for b in range(B - 2, -1, -1):
        beta = _norm(adj(beta * E[b + 1][:, None], ops[b]))
        gg = (alpha[b].astype(np.float64) * beta).sum(1)
        gam[b] = gg / max(gg.sum(), 1e-300)
    mR_s = gam @ H.R
    edge = float(gam[:, :2].sum() + gam[:, -2:].sum()) / B

    out = {}
    for nm, mR in (('filt', mR_f), ('smooth', mR_s)):
        u = np.empty(T)
        for b, (i0, i1) in enumerate(blocks):
            u[i0:i1] = mR[b] + ref[i0:i1]
        out[nm] = u
    if want_mode:
        mo = H.R[np.argmax(gam, axis=1)]
        u = np.empty(T)
        for b, (i0, i1) in enumerate(blocks):
            u[i0:i1] = mo[b] + ref[i0:i1]
        out['mode'] = u
    out['edge'] = edge
    if want_rate:
        out['rate_mean_f'] = rate_mean_f; out['rate_sd_f'] = rate_sd_f
        out['edge_q'] = edge_q
    return out


# ===========================================================================
# models:  name -> (frame dip source, rate reversion target source)
# The ONLY physics knob is `rm`.  `frame` is a coordinate choice, so
# M2~=M1 and M3~=M0 are internal consistency checks on the discretisation.
# ===========================================================================
MODELS = {
    'M0': ('ir', 'zero'),    # the INCUMBENT'S model  -> sanity gate
    'M1': ('surf', 'surf'),  # V5 dip prior + residual reparam
    'M2': ('ir', 'surf'),    # dip prior ONLY
    'M3': ('surf', 'zero'),  # reparam ONLY
}


def _rmse(a, b):
    e = np.asarray(a, float) - np.asarray(b, float)
    return float(np.sqrt(np.mean(e * e)))


def process_well(wd, surface, args):
    hw = wd.features.copy().reset_index(drop=True)
    tw = wd.typewell.copy()
    tvt_in = hw['TVT_input'].to_numpy(float)
    ev_idx = np.flatnonzero(~np.isfinite(tvt_in))
    kn_idx = np.flatnonzero(np.isfinite(tvt_in))
    if len(ev_idx) < 50 or len(kn_idx) < 10 or wd.tvt_true is None:
        return None
    X = hw['X'].to_numpy(float); Y = hw['Y'].to_numpy(float)
    Z = hw['Z'].to_numpy(float); MD = hw['MD'].to_numpy(float)
    ps = int(kn_idx[-1])
    last_tvt = float(tvt_in[ps]); md_ps = float(MD[ps])
    U_ps = last_tvt + float(Z[ps])          # OBSERVED (V4) -- exact
    truth = np.asarray(wd.tvt_true, float)[ev_idx]

    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].to_numpy(float)
    tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).to_numpy(float)
    gs, ir = heel_stats(hw, tw_tvt, tw_gr)
    gr_v = (hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
            .to_numpy(float)[ev_idx])
    md_v = MD[ev_idx]; z_v = Z[ev_idx]
    T = len(ev_idx)

    out = dict(wid=wd.well_id, n_ev=int(T), md_span=float(md_v[-1] - md_ps),
               ir=ir, gs=gs, dmd_med=float(np.median(np.diff(md_v))))
    if args.out_npz:
        out['_ids'] = ['%s_%d' % (wd.well_id, int(i)) for i in ev_idx]
        out['_truth'] = np.asarray(truth, float)

    # ---- surface (neighbours only) ----------------------------------------
    su = surf_u(wd, surface, X, Y, Z, ev_idx, ps, last_tvt, args.exclude_radius)
    gsurf = surf_dip(su, md_v, args.surf_smooth) if su is not None else None
    out['has_surf'] = su is not None
    if su is not None:
        # DIAGNOSTIC ONLY (truth-using, feeds nothing): how good is the surface?
        out['surf_rmse'] = _rmse(su - z_v, truth)
        out['surf_dip_mean'] = float(gsurf.mean())

    # ---- blocks ------------------------------------------------------------
    L = args.block
    blocks = [(i, min(i + L, T)) for i in range(0, T, L)]
    if len(blocks) > 1 and blocks[-1][1] - blocks[-1][0] < L // 4:
        blocks[-2] = (blocks[-2][0], blocks[-1][1]); blocks.pop()
    B = len(blocks)
    out['n_blocks'] = B

    H = GridHMM(h_r=args.h_r, r_max=args.r_max, h_q=args.h_q, q_max=args.q_max, L=L)

    # ---- CONTROL: the full incumbent, via rogii_repro (imported, untouched) --
    t0 = time.time()
    pred_arr, liks = R.run_pf_seeds(hw, tw, n_particles=args.n_particles,
                                    n_seeds=args.n_seeds)
    pf_by_scale = R.blend_pf_seeds(pred_arr, liks)
    _, variant, _, _ = R.selector_well_code(hw)
    tvt_beam = R.run_beam_ensemble(hw, tw)
    full = R.apply_selector_variant(variant, pf_by_scale, tvt_beam, last_tvt, hw=hw, tw=tw)
    ctrl = np.asarray(R.apply_projection(hw, ev_idx, np.asarray(full, float)[ev_idx]), float)
    out['sse_ctrl'] = float(np.sum((ctrl - truth) ** 2)); out['rmse_ctrl'] = _rmse(ctrl, truth)
    out['t_ctrl'] = time.time() - t0

    # ---- the HMM models ----------------------------------------------------
    for name, (frame, rmsrc) in MODELS.items():
        if name not in args.models:
            continue
        if (frame == 'surf' or rmsrc == 'surf') and su is None:
            continue
        t0 = time.time()
        blk = lambda v: np.array([float(np.mean(v[i0:i1])) for i0, i1 in blocks])
        gbar_b = np.full(B, ir) if frame == 'ir' else blk(gsurf)
        rm_b = (np.zeros(B) if rmsrc == 'zero'
                else (np.full(B, ir) if rmsrc == 'ir' else blk(gsurf)))
        r = solve_well(H, md_v, z_v, gr_v, tw_tvt, tw_gr, gs, U_ps, md_ps, ir,
                       gbar_b, rm_b, blocks, want_mode=args.mode)
        out['edge_' + name] = r['edge']
        out['t_' + name] = time.time() - t0
        for est in (['filt', 'smooth'] + (['mode'] if args.mode else [])):
            tvt = r[est] - z_v
            for suff, p in (('', tvt),
                            ('_proj', np.asarray(R.apply_projection(hw, ev_idx, tvt), float))):
                lab = '%s_%s%s' % (name, est, suff)
                out['sse_' + lab] = float(np.sum((p - truth) ** 2))
                out['rmse_' + lab] = _rmse(p, truth)
                if args.out_npz:
                    if lab == 'M0_filt_proj':
                        out['_pred_m0'] = np.asarray(p, float)
                    elif lab == 'M2_filt_proj':
                        out['_pred_m2'] = np.asarray(p, float)
    return out


def all_labels(args):
    labs = ['ctrl']
    for name in MODELS:
        if name not in args.models:
            continue
        for est in (['filt', 'smooth'] + (['mode'] if args.mode else [])):
            for suff in ('', '_proj'):
                labs.append('%s_%s%s' % (name, est, suff))
    return labs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_wells', type=int, default=28)
    ap.add_argument('--n_seeds', type=int, default=128)
    ap.add_argument('--n_particles', type=int, default=500)
    ap.add_argument('--marker', default='ASTNU')
    ap.add_argument('--exclude_radius', type=float, default=500.0)
    ap.add_argument('--surf_smooth', type=float, default=200.0)
    ap.add_argument('--models', default='M0,M1,M2,M3')
    ap.add_argument('--block', type=int, default=40)
    ap.add_argument('--h_r', type=float, default=0.1)
    ap.add_argument('--r_max', type=float, default=200.0)
    ap.add_argument('--h_q', type=float, default=0.005)
    ap.add_argument('--q_max', type=float, default=0.15)
    ap.add_argument('--mode', action='store_true', help='also report the posterior MODE (re-check V1)')
    ap.add_argument('--jobs', type=int, default=28)
    ap.add_argument('--split', default='train')
    ap.add_argument('--npz', default='/home/hice1/kpatel3009/scratch/rogii/repro/multimodal_candidates.npz')
    ap.add_argument('--out_json', default='')
    ap.add_argument('--out_npz', default='')
    ap.add_argument('--selftest_only', action='store_true')
    args = ap.parse_args()
    args.models = set(args.models.split(','))

    print('=== GRID-HMM EXACT SMOOTHER: filter vs smoother, identical model ===', flush=True)
    if not selftest(L_use=args.block):
        print('*** SELFTEST FAILED -- ABORTING ***', flush=True); sys.exit(1)
    if args.selftest_only:
        return

    t0 = time.time()
    wells = load_dataset(data_root(), args.split)
    wells = {w: d for w, d in wells.items() if d.tvt_true is not None and d.tops is not None}
    print('[load] %d wells %.0fs' % (len(wells), time.time() - t0), flush=True)
    surface = MarkerSurface(wells, marker=args.marker)
    print('[surface] %d bins marker=%s excl_r=%g %.0fs'
          % (len(surface.bx), args.marker, args.exclude_radius, time.time() - t0), flush=True)

    base = {}
    try:
        z = np.load(args.npz, allow_pickle=True)
        base = {w: float(np.asarray(z['rmse'][i], float)[0]) for i, w in enumerate(z['wids'])}
        del z
    except Exception as e:
        print('[warn] no base npz (%r) -- ctrl gate skipped' % (e,), flush=True)

    wids = [w for w in TAIL_WELLS if w in wells]
    for w in sorted(wells):
        if len(wids) >= args.n_wells:
            break
        if w not in wids:
            wids.append(w)
    wids = wids[:args.n_wells] if args.n_wells > 0 else sorted(wells)
    labs = all_labels(args)
    Hd = GridHMM(h_r=args.h_r, r_max=args.r_max, h_q=args.h_q, q_max=args.q_max, L=args.block)
    print('[grid] R: %d bins @ %.3f ft (+-%g)   q: %d bins @ %.4f (+-%g)   block=%d ft'
          % (Hd.n_r, args.h_r, args.r_max, Hd.n_q, args.h_q, args.q_max, args.block), flush=True)
    print('[grid] alpha store = %.0f MB/well/model @ 4531 stations'
          % (Hd.n_r * Hd.n_q * 4 * (4531 // args.block) / 1e6), flush=True)
    print('[run] %d wells jobs=%d models=%s n_seeds=%d' % (len(wids), args.jobs,
          sorted(args.models), args.n_seeds), flush=True)

    from joblib import Parallel, delayed

    def one(wid):
        t = time.time()
        try:
            r = process_well(wells[wid], surface, args)
        except Exception:
            import traceback
            print('[ERR] %s\n%s' % (wid, traceback.format_exc()), flush=True)
            return None
        if r is not None:
            r['base'] = base.get(wid, np.nan)
            print('[well] %-10s n=%5d base=%7.3f | %s | %.0fs'
                  % (wid, r['n_ev'], r['base'],
                     ' '.join('%s=%7.3f' % (l, r.get('rmse_' + l, np.nan)) for l in labs),
                     time.time() - t), flush=True)
        return r

    res = [r for r in Parallel(n_jobs=args.jobs, backend='loky')(delayed(one)(w) for w in wids)
           if r is not None]

    if args.out_json:
        import json
        json.dump([{k: (bool(v) if isinstance(v, (bool, np.bool_)) else
                        float(v) if isinstance(v, (int, float, np.floating)) else v)
                    for k, v in r.items() if not k.startswith('_')} for r in res], open(args.out_json, 'w'), indent=1)
        print('wrote ' + args.out_json, flush=True)

    if args.out_npz:
        ids = []; wl = []; pm0 = []; pm2 = []; tr = []
        for r in res:
            if r is None or '_ids' not in r:
                continue
            n = len(r['_ids'])
            ids += list(r['_ids']); wl += [r['wid']] * n
            tr.append(r['_truth'])
            pm0.append(r['_pred_m0'] if '_pred_m0' in r else np.full(n, np.nan))
            pm2.append(r['_pred_m2'] if '_pred_m2' in r else np.full(n, np.nan))
        np.savez_compressed(os.path.expanduser(args.out_npz),
            id=np.array(ids).astype(str), well=np.array(wl).astype(str),
            pred_m0=np.concatenate(pm0), pred_m2=np.concatenate(pm2),
            truth=np.concatenate(tr))
        print('wrote npz %s (%d rows)' % (args.out_npz, len(ids)), flush=True)

    # ---- GATE: our ctrl IS the incumbent (R.* verbatim) -> must equal saved ---
    d = np.array([abs(r['rmse_ctrl'] - r['base']) for r in res if np.isfinite(r.get('base', np.nan))])
    print('\n=== GATE: ctrl vs the saved incumbent pool ===')
    if len(d):
        print('   n=%d  max|drmse|=%.3e  %s' % (len(d), d.max(),
              'OK' if d.max() < 1e-9 else '*** HARNESS BROKEN - DO NOT TRUST NUMBERS ***'))

    tail = [r for r in res if r['rmse_ctrl'] > TAIL_THRESH]
    good = [r for r in res if r['rmse_ctrl'] <= TAIL_THRESH]

    def pooled(rs, lab):
        n = sum(r['n_ev'] for r in rs if np.isfinite(r.get('sse_' + lab, np.nan)))
        s = sum(r['sse_' + lab] for r in rs if np.isfinite(r.get('sse_' + lab, np.nan)))
        return float(np.sqrt(s / n)) if n else np.nan

    print('\n=== EXACT GRID-HMM: %d smoke wells (TAIL-ENRICHED: %d tail / %d good) ==='
          % (len(res), len(tail), len(good)))
    print('    The smoke is 8/28 tail vs 72/773 in reality => pooled RMSE is NOT')
    print('    comparable to the 773-well 10.1420.  Compare ONLY against ctrl here.')
    print('    Reference (prior agents, SAME 28 wells):')
    print('      ctrl (incumbent PF): ALL 17.7728 | TAIL 31.4661 | GOOD 6.0950')
    print('      level-fusion a=0.05: ALL  9.9354 | TAIL 11.5377 | GOOD 9.1918')
    print('\n   %-22s %9s %9s %9s %9s %9s   %s'
          % ('config', 'ALL', 'TAIL', 'GOOD', 'dALL', 'dGOOD', 'good_worse'))
    p0 = pooled(res, 'ctrl'); g0 = pooled(good, 'ctrl')
    for l in labs:
        gw = sum(1 for r in good if np.isfinite(r.get('rmse_' + l, np.nan))
                 and r['rmse_' + l] > r['rmse_ctrl'] + 1e-9)
        print('   %-22s %9.4f %9.4f %9.4f %+9.4f %+9.4f   %d/%d'
              % (l, pooled(res, l), pooled(tail, l), pooled(good, l),
                 pooled(res, l) - p0, pooled(good, l) - g0, gw, len(good)), flush=True)

    # ---- THE HEADLINE: filter vs smoother inside the identical model --------
    print('\n=== HEADLINE: does the BACKWARD PASS help?  (same model, same emission) ===')
    print('   %-6s %-6s %10s %10s %10s' % ('model', 'proj', 'dALL', 'dTAIL', 'dGOOD'))
    for name in MODELS:
        if name not in args.models:
            continue
        for suff in ('', '_proj'):
            f = '%s_filt%s' % (name, suff); s = '%s_smooth%s' % (name, suff)
            if ('sse_' + f) not in (res[0] if res else {}):
                continue
            print('   %-6s %-6s %+10.4f %+10.4f %+10.4f'
                  % (name, suff or 'raw', pooled(res, s) - pooled(res, f),
                     pooled(tail, s) - pooled(tail, f), pooled(good, s) - pooled(good, f)))
    print('   (negative = the smoother is BETTER)')

    print('\n=== per-well RMSE ===')
    print('   %-10s %8s %8s %s' % ('well', 'ctrl', 'surfRMSE', ' '.join('%10s' % l[:10] for l in labs[1:])))
    for r in sorted(res, key=lambda r: -r['rmse_ctrl']):
        print('   %-10s %8.3f %8.2f %s'
              % (r['wid'], r['rmse_ctrl'], r.get('surf_rmse', np.nan),
                 ' '.join('%10.3f' % r.get('rmse_' + l, np.nan) for l in labs[1:])))

    em = [r[k] for r in res for k in r if k.startswith('edge_')]
    print('\n[diag] mean posterior mass in the outer 2 R bins: %.2e (must be ~0; if not,'
          ' widen --r_max)' % (np.mean(em) if em else np.nan))
    tc = np.mean([r['t_ctrl'] for r in res]);
    for name in MODELS:
        k = 't_' + name
        v = [r[k] for r in res if k in r]
        if v:
            print('[time] %s: %.1fs/well   (ctrl PF: %.1fs/well)' % (name, np.mean(v), tc))
    print('\n[total] %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
