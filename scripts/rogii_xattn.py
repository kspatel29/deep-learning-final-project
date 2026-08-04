#!/usr/bin/env python
"""EMISSION CALIBRATION SWEEP on the EXACT grid-HMM decoder.

THE CONTROL that must exist before any learned cost volume is believed.

=== WHAT THIS TESTS ========================================================
E4 claims: "the hand-made Gaussian single-sample GR emission is MIS-SPECIFIED;
only representation learning can fix it", evidenced by exact inference of the
incumbent's own model going bimodal and wrecking GOOD wells (6.10 -> 11.22).

Two MEASURED facts (scripts/probe_scale_xattn.py, scripts/probe2_xattn.py, all
773 train wells) say the emission is instead MIS-CALIBRATED:

 (a) `gs` is inflated 3.68x by a fillna(0) BUG.  rogii_repro computes
     gs = std(heel GR.fillna(0) - typewell(TVT_input)).  EVERY well has NaN
     heel GR (median 20.3% of heel rows) -> those become 0.0 -> the sd blows up.
     gs_incumbent med 38.64 | interp-fixed 13.40 | ORACLE suffix resid sd 10.42.
     => the per-station emission is ~13.5x too FLAT.

 (b) the per-station PRODUCT assumes the GR residual is INDEPENDENT.  It is not:
     integrated autocorrelation tau_eff ~ 104 (corr length 26 ft).
     => the product OVERCOUNTS information ~104x.

     NET 104/13.5 ~ 7.7x too SHARP.  The bug was accidentally cancelling most of
     the overcounting; the PF's sampling noise supplied the rest.  Solving the
     same model EXACTLY removed that accidental regularisation -> it locks onto
     noise -> exactly the bimodality E4 saw.  So E4's evidence is explained
     WITHOUT any appeal to representation learning.

 (c) there is real signal being left on the table, all of it cheap:
       - smoothing the lateral GR ~51 ft: oracle R^2 0.396 -> 0.597
         (the lateral GR decorrelates in 37 ft MD, while traversing ONE typewell
          GR correlation length costs ~3500 ft MD => the fast lateral wiggle is
          NOT stratigraphic.  A window "wiggle-shape" matcher would fit noise.)
       - heel-fitted affine lateral<->typewell calibration (LEGAL): R^2 .396->.421,
         wells with R^2<=0: 16.7% -> 9.4%.  Oracle affine gain med 0.759 => the
         identity map the incumbent assumes is simply wrong.

So: sweep {gs fix, GR smoothing, heel affine, temperature tau} on the SAME exact
decoder with the SAME hand-made emission form.  If a scalar temperature on the
EXISTING emission beats ctrl GOOD 6.0950, then the bottleneck was CALIBRATION,
not representation, and E4 is refuted in its strong form.

=== GATES ==================================================================
 GATE 1  ctrl == the saved incumbent pool (R.* imported verbatim).
 GATE 2  emit=id, tau=1 IS the hand-made emission -> must reproduce
         rogii_gridhmm's published ALL 15.73 | TAIL 23.27 | GOOD 11.22.
 --rand_wells  a RANDOM (non-tail-enriched) subset scored alongside, because a
         tail-enriched smoke already fooled this project once (fusion looked
         like 9.94 on the smoke and was 12.47 on the full 773).

Decoder, dynamics, surface prior, integrity rules: COPIED from
scripts/rogii_gridhmm.py (which is NOT imported and NOT modified -- other jobs
re-import its dependencies).  src/tvt/rogii_repro.py is imported, NEVER touched.
Original header follows.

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
    def __init__(self, h_r=0.1, r_max=200.0, h_q=0.005, q_max=0.15, L=40,
                 vn=VN, pn=PN):
        # vn/pn are threaded EXPLICITLY (not read from module globals) because
        # joblib's loky workers re-import this module and would silently get the
        # defaults back -- the same footgun the brief warns about for
        # src/tvt/rogii_repro.py.
        self.vn = float(vn); self.pn = float(pn)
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
        s = self.vn * np.sqrt((1.0 - MOM ** (2 * n)) / (1.0 - MOM ** 2))
        # q_end = A*q_start + c.  c simultaneously (a) applies the reversion
        # target rm in ABSOLUTE rate space and (b) re-registers the moving frame:
        #   q_end = rate_end - rbar_next
        #         = rm(1-A) + A*(q_start + rbar_b) - rbar_next
        c = rm_b * (1.0 - A) + A * rbar_b - rbar_next
        K = rate_kernel(self.q_edges, self.q, A, c, s)
        vc = ou_block_moments(n, vn=self.vn, pn=self.pn)[5]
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
               gbar_b, rm_b, blocks, em=None, want_mode=False, want_rate=False):
    """EXACT forward-backward on the (R, q) grid.

    Returns dict with per-station U estimates:
      'filt'   E[U_i | y_{1:b(i)}]  -- block-causal filter (<= L ft of lookahead,
                                        which is CONSERVATIVE for the A/B: it can
                                        only make the filter look BETTER)
      'smooth' E[U_i | y_{1:T}]     -- the fixed-interval smoother
      'mode'   argmax of the smoothed R-marginal (to re-confirm V1: mean > mode)
    """
    if em is None:      # the incumbent's emission, verbatim
        em = dict(gr=gr_v, gs=gs, gain=1.0, off=0.0, tau=1.0, cap=600.)
    em.setdefault('logC', None); em.setdefault('tau', 1.0)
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

    # ---- emissions ---------------------------------------------------------
    # Generalisation of the incumbent's emission by FOUR calibration knobs.  At
    # em = dict(gr=gr_v, gs=gs, gain=1, off=0, tau=1, cap=600) this is the
    # ORIGINAL, LINE-FOR-LINE (gate: EM_ID must reproduce rogii_gridhmm).
    #   gr   : the lateral GR actually matched (optionally SMOOTHED -- measured:
    #          smoothing ~51 ft raises oracle R^2 0.396 -> 0.597, because the
    #          lateral GR decorrelates in 37 ft MD while the typewell is ~constant
    #          over that span => the fast wiggle is noise, not stratigraphy).
    #   gs   : noise sd.  The incumbent's is inflated 3.68x by a fillna(0) bug on
    #          the heel (every well has NaN heel GR, median 20.3% of rows).
    #   gain/off : per-well AFFINE lateral<->typewell calibration, fitted on the
    #          HEEL only (TVT_input + typewell => LEGAL, no label touched).
    #          Measured oracle gain median 0.759 => the identity map is wrong.
    #   tau  : TEMPERATURE.  The per-station product treats the residual as
    #          independent; it is NOT (integrated autocorrelation tau_eff ~ 104),
    #          so the product overcounts information by ~tau_eff.  Dividing the
    #          block log-lik by tau divides the whole-well log-lik by tau.
    E = np.empty((B, H.n_r))
    emax = np.zeros(B)      # the per-block log-offset removed when building E;
                            # added back so the evidence is comparable ACROSS
                            # configs with DIFFERENT emissions (without this the
                            # likelihood weights would compare apples to oranges).
    tau = em['tau']
    if em.get('gr_off'):
        # ---- GR ABLATION: the emission is UNIFORM. --------------------------
        # NB the key is `gr_off`, NOT `off`: `off` is already the affine OFFSET,
        # so a nonzero calGS51A offset would silently ablate GR.
        # The decode becomes the dip prior + dynamics propagated from the PS
        # (where TVT is OBSERVED, so the initial condition is EXACT) -- i.e.
        # pure dead reckoning with NO GR matching at all.  This BOUNDS what the
        # GR channel is worth inside this decoder.  Motivated by: the hand
        # emission's block CE is 8.79 vs uniform 7.46 (WORSE than knowing
        # nothing), score_gr-weighted means are the worst estimator in-band, and
        # there is no GR wiggle signature at window scale.
        E[:] = 1.0
    elif em.get('logC') is not None:
        # ---- LEARNED cost volume ------------------------------------------
        # logC[i, k] = the learned log-emission of station i at TVT = grid[k].
        # Interpolated onto the R grid EXACTLY as the hand-made emission
        # interpolates the typewell: R bin r <-> TVT = R[r] + ref[i] - z[i].
        # So this is a DROP-IN replacement of the emission and nothing else
        # about the decoder changes -- the A/B is of the emission alone.
        lc = em['logC']; tg = em['grid']
        for b, (i0, i1) in enumerate(blocks):
            lg = np.zeros(H.n_r)
            for i in range(i0, i1):
                lg += np.interp(H.R + (ref[i] - z_v[i]), tg, lc[i])
            if tau != 1.0:
                lg = lg / tau
            emax[b] = lg.max(); E[b] = np.exp(lg - emax[b])
    else:
        gr_e = em['gr']; gs_e = em['gs']; ga = em['gain']; go = em['off']
        cap = em['cap']
        for b, (i0, i1) in enumerate(blocks):
            lg = np.zeros(H.n_r)
            for i in range(i0, i1):
                eg = np.interp(H.R + (ref[i] - z_v[i]), tw_tvt, tw_gr)
                d = (gr_e[i] - (ga * eg + go)) / gs_e
                lg -= 0.5 * np.minimum(d * d, cap)
            if tau != 1.0:
                lg = lg / tau
            emax[b] = lg.max(); E[b] = np.exp(lg - emax[b])

    # ---- the PF's TVT CLIP, as a hard prior the HMM otherwise lacks ---------
    # run_particle_filter does np.clip(tvt_p, tw_tvt[0]-100, tw_tvt[-1]+100)
    # EVERY station.  That is a real (if crude) prior -- "the bit stays within
    # 100 ft of the typewell's logged interval" -- and the grid-HMM has no
    # equivalent, so on drifting wells it is free to wander where the PF cannot.
    # Applied as an indicator on the R grid (TVT = R + ref[i] - z[i]).
    if em.get('clip'):
        for b, (i0, i1) in enumerate(blocks):
            i = (i0 + i1) // 2
            tvt_of_R = H.R + (ref[i] - z_v[i])
            ok = (tvt_of_R >= tw_tvt[0] - 100.0) & (tvt_of_R <= tw_tvt[-1] + 100.0)
            E[b] = E[b] * ok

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

    # The forward normalisers give the MODEL EVIDENCE log p(y_{1:T} | model), the
    # exact analogue of the PF's per-seed `log_lik` that blend_pf_seeds tempers.
    # It lets an ensemble of EXACT posteriors over VARIED models be weighted the
    # same way the incumbent weights its 128 seeds -- so the comparison
    # "principled hedge vs accidental hedge" is like-for-like.
    # `emax` (the per-block offset removed when E was built) is added back, so
    # this IS comparable across configs with different emissions.  Caveat kept
    # explicit: for tau != 1 it is a TEMPERED pseudo-evidence, not a true one --
    # which is exactly what blend_pf_seeds uses too.  Equal weights are always
    # reported alongside so the conclusion never rests on it.
    alpha = np.empty((B, H.n_r, H.n_q), dtype=np.float32)
    ll = float(emax.sum())
    a = fwd(a, op0); t = a * E[0][:, None]
    ll += np.log(max(t.sum(), 1e-300)); a = _norm(t); alpha[0] = a
    for b in range(1, B):
        a = fwd(a, ops[b - 1]); t = a * E[b][:, None]
        ll += np.log(max(t.sum(), 1e-300)); a = _norm(t); alpha[b] = a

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
    out['loglik'] = float(ll)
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

    # WIDEN: the PF's EFFECTIVE dynamics are NOT the nominal AR(1) this grid
    # implements.  On every resample (n_eff < 0.5N, which fires constantly) the PF
    # injects RP=0.1 of position jitter and RR=0.001 of rate jitter -- process
    # noise that is absent from the model -- and it clips TVT to the typewell
    # range +-100.  So the PF is effectively solving a WIDER model.  That is a
    # concrete alternative to "hedging over modes" for why the seed blend beats
    # the exact posterior, and it costs one knob to test.
    Hs = {}
    for wf in args.widen:
        Hs[wf] = GridHMM(h_r=args.h_r, r_max=args.r_max, h_q=args.h_q,
                         q_max=args.q_max, L=L, vn=VN * wf, pn=PN * wf)
    out['widen'] = list(args.widen)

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

    # ---- DECOMPOSITION OF THE CONTROL (free: the seed pool is already computed)
    # The premise "the grid-HMM solves the incumbent's OWN model exactly" is FALSE
    # unless a SINGLE PF equals the incumbent.  `blend_pf_seeds` computes
    #     sum_s w_s * PF_s,   w_s ~ exp(loglik_s / scale),  s = 1..128 SEEDS
    # i.e. the incumbent is a LIKELIHOOD-WEIGHTED AVERAGE OVER 128 INDEPENDENT PF
    # RUNS, each of which (500 particles) collapses onto a DIFFERENT mode.  That
    # is a mode ENSEMBLE, not a posterior mean of one model.  So attribute the
    # ctrl's score across: one seed -> plain seed mean -> tempered blends -> the
    # full selector+beam+residual stack.  Whatever the exact HMM is competing
    # with, we should at least know WHICH of these it has to beat.
    def _score(lab, p):
        p = np.asarray(R.apply_projection(hw, ev_idx, np.asarray(p, float)[ev_idx]), float)
        out['sse_' + lab] = float(np.sum((p - truth) ** 2))
        out['rmse_' + lab] = _rmse(p, truth)

    _score('pf_seed0', pred_arr[0])                       # ONE particle filter
    _score('pf_seed1', pred_arr[1])                       # another, to size seed noise
    _score('pf_mean', pf_by_scale['pf_mean'])             # unweighted 128-seed mean
    for sc in R.SELECTOR_SCALES:
        _score('pf_s%g' % sc, pf_by_scale['pf_scale_%g' % sc])
    out['pf_seed_sd'] = float(np.mean(np.std(pred_arr[:, ev_idx], axis=0)))

    # ---- MODE-LEVEL TEMPERING ON THE PF's OWN MODES ------------------------
    # WHY THIS OBJECT.  The principled "sample paths from the exact posterior"
    # is forward-filtering backward-sampling -- but averaging EXACT posterior
    # samples converges to the posterior MEAN, which we measured at 10.2.  So
    # exact sampling can NOT reproduce the PF's advantage, and the PF's seeds
    # are therefore NOT samples: each 500-particle run COLLAPSES onto one mode
    # and reports (approximately) that mode's own path.  blend_pf_seeds is thus
    #     sum_k w_k * path_k ,  w_k ~ exp(ll_k / scale)
    # a TEMPERED mode mixture, where the true posterior would use w_k ~ exp(ll_k).
    # Tempering the MODE weights is the whole trick.  So the right object is
    # DISTINCT GLOBAL TRAJECTORIES + tempered evidence -- not per-station
    # marginal peaks (which are not paths at all).
    # The 128 seed paths ARE those modes, already computed.  Cluster them and
    # temper the clusters.  This separates two things blend_pf_seeds conflates:
    #   'cnt' w_k ~ n_k*exp(ll_k/s)  -- how MANY seeds fell into mode k (luck)
    #   'eq'  w_k ~    exp(ll_k/s)   -- the mode's EVIDENCE alone (deliberate)
    # GATE: thresh=0 (every seed its own cluster) + 'cnt' must reproduce
    # pf_s{scale} EXACTLY -- that is a hard check that this machinery is the
    # incumbent's own operation, re-expressed.
    Pv = pred_arr[:, ev_idx]                              # (S, T) seed paths
    llv = np.asarray(liks, float)
    mu = Pv.mean(1)                                       # mode coordinate
    o = np.argsort(mu)
    for th in args.mode_thresh:
        grp = []
        for i in o:
            if grp and (mu[i] - mu[grp[-1][-1]]) <= th:
                grp[-1].append(int(i))
            else:
                grp.append([int(i)])
        reps = np.stack([Pv[g].mean(0) for g in grp], 0)          # mode paths
        out['nmode_t%g' % th] = len(grp)
        z = llv - llv.max()
        for sc in args.mode_scales:
            e = np.exp(z / sc)
            for wm in ('cnt', 'eq'):
                if wm == 'cnt':
                    # w_k = sum over the mode's members: this is the SEED blend
                    # regrouped, so a mode that 128 seeds fell into counts 128x.
                    # At thresh=0 (every seed its own mode) this is EXACTLY
                    # blend_pf_seeds -> the gate below must reproduce pf_s{sc}.
                    w = np.array([e[g].sum() for g in grp])
                else:
                    # w_k = the mode's BEST evidence only: the count -- i.e. how
                    # lucky the 500-particle collapse was -- is stripped out.
                    # THIS is the deliberate operation; 'cnt' is the accident.
                    w = np.array([e[g].max() for g in grp])
                w = w / max(w.sum(), 1e-300)
                p = (w[:, None] * reps).sum(0)
                pr = np.asarray(R.apply_projection(hw, ev_idx, p), float)
                lab = 'MODE_t%g_%s_s%g' % (th, wm, sc)
                out['sse_' + lab] = float(np.sum((pr - truth) ** 2))
                out['rmse_' + lab] = _rmse(pr, truth)

    # ---- emission calibration pieces (ALL fitted on the HEEL => LEGAL) ------
    gr_full = (hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
               .to_numpy(float))
    # gs, interp-fixed: the incumbent fills heel GR NaNs with ZERO (median 20.3%
    # of heel rows are NaN in EVERY well) which inflates the noise sd 3.68x.
    tw_at_k = np.interp(tvt_in[kn_idx], tw_tvt, tw_gr)
    gs_fix = float(np.clip(np.nanstd(gr_full[kn_idx] - tw_at_k), 10., 60.))
    out['gs_fix'] = gs_fix
    # heel-fitted affine calibration of the lateral<->typewell map
    A = np.column_stack([tw_at_k, np.ones(len(kn_idx))])
    try:
        cf = np.linalg.lstsq(A, gr_full[kn_idx], rcond=None)[0]
        if not np.isfinite(cf).all() or not (0.05 < cf[0] < 5.0):
            cf = np.array([1.0, 0.0])
    except Exception:
        cf = np.array([1.0, 0.0])
    out['aff_gain'] = float(cf[0]); out['aff_off'] = float(cf[1])
    # smoothed lateral GR (smoothing is applied to the FULL log, then sliced, so
    # the window is not truncated at the PS)
    sm_cache = {}

    def gr_for(sm):
        if sm <= 1:
            return gr_v
        if sm not in sm_cache:
            sm_cache[sm] = uniform_filter1d(gr_full, int(sm) | 1, mode='nearest')[ev_idx]
        return sm_cache[sm]

    def em_for(cfg):
        if cfg.emit == 'off':                # GR ABLATED: uniform emission
            return dict(gr_off=True, tau=1.0, clip=args.clip)
        if cfg.emit == 'dl':                 # the LEARNED cost volume (frozen)
            return dict(logC=args.dl[0][wd.well_id], grid=args.dl[1][wd.well_id],
                        tau=cfg.tau, clip=args.clip)
        if cfg.emit == 'id':                 # the incumbent's emission, verbatim
            return dict(gr=gr_v, gs=gs, gain=1.0, off=0.0, tau=cfg.tau, cap=600.,
                        clip=args.clip)
        g = gr_for(cfg.sm)
        gsu = gs_fix if cfg.gsfix else gs
        if cfg.aff:
            # refit gs to the AFFINE residual so the noise sd stays consistent
            gsu = float(np.clip(np.nanstd(gr_full[kn_idx] - (cf[0] * tw_at_k + cf[1])),
                                10., 60.)) if cfg.gsfix else gs
            return dict(gr=g, gs=gsu, gain=float(cf[0]), off=float(cf[1]),
                        tau=cfg.tau, cap=600.)
        return dict(gr=g, gs=gsu, gain=1.0, off=0.0, tau=cfg.tau, cap=600.)

    # ---- the HMM models x emission configs ---------------------------------
    ens = {}          # est -> list of (pred_tvt, loglik) over ALL model x cfg
    blk = lambda v: np.array([float(np.mean(v[i0:i1])) for i0, i1 in blocks])
    for name, (frame, rmsrc) in MODELS.items():
        if name not in args.models:
            continue
        if (frame == 'surf' or rmsrc == 'surf') and su is None:
            continue
        gbar_b = np.full(B, ir) if frame == 'ir' else blk(gsurf)
        rm_b = (np.zeros(B) if rmsrc == 'zero'
                else (np.full(B, ir) if rmsrc == 'ir' else blk(gsurf)))
        for cfg in args.cfgs:
            if cfg.emit == 'dl':
                if args.dl is None or wd.well_id not in args.dl[0]:
                    continue
                if args.dl[0][wd.well_id].shape[0] != T:
                    print('[ERR] %s dl logC rows %d != %d suffix stations -- SKIPPED'
                          % (wd.well_id, args.dl[0][wd.well_id].shape[0], T), flush=True)
                    continue
            for wf in args.widen:
                t0 = time.time()
                r = solve_well(Hs[wf], md_v, z_v, gr_v, tw_tvt, tw_gr, gs, U_ps,
                               md_ps, ir, gbar_b, rm_b, blocks, em=em_for(cfg),
                               want_mode=args.mode)
                key = '%s|%s%s' % (name, cfg.name, '' if wf == 1.0 else '|w%g' % wf)
                out['edge_' + key] = r['edge']
                out['t_' + key] = time.time() - t0
                out['ll_' + key] = r.get('loglik', np.nan)
                for est in (['filt', 'smooth'] + (['mode'] if args.mode else [])):
                    tvt = r[est] - z_v
                    ens.setdefault(est, []).append((tvt, r.get('loglik', np.nan)))
                    for suff, p in (('', tvt),
                                    ('_proj', np.asarray(R.apply_projection(hw, ev_idx, tvt), float))):
                        lab = '%s|%s%s' % (key, est, suff)
                        out['sse_' + lab] = float(np.sum((p - truth) ** 2))
                        out['rmse_' + lab] = _rmse(p, truth)

    # ---- ENSEMBLE OF EXACT POSTERIORS OVER DELIBERATELY VARIED MODELS ------
    # The incumbent's 128 noisy PFs of ONE model are an ACCIDENTAL hedge: each
    # 500-particle run collapses onto a different mode (measured seed spread 3.67
    # ft), and averaging them is worth ~5 RMSE on GOOD.  A crude mixture beating
    # the EXACT posterior mean of the same model proves the model is misspecified
    # -- and says the profitable response is MORE HEDGING.
    # So: hedge on PURPOSE.  Average the posterior MEANS of exactly-solved models
    # that differ in the ways we have measured to matter (gs incl. the
    # fillna(0)-fixed 13.4 vs the incumbent's 38.6, tau, GR smoothing ~51 ft,
    # heel-affine calibration, rate-reversion 0 vs the surface gradient r_surf).
    # Equal weights AND likelihood-tempered weights (the exact analogue of
    # blend_pf_seeds), swept over the same scales the incumbent uses.
    for est, lst in ens.items():
        if len(lst) < 2:
            continue
        P = np.stack([p for p, _ in lst], 0)
        LL = np.array([l for _, l in lst], float)
        cands = [('eq', np.full(len(lst), 1.0 / len(lst)))]
        if np.isfinite(LL).all():
            lln = LL - LL.max()
            for sc in R.SELECTOR_SCALES:
                w = np.exp(lln / float(sc)); w /= w.sum()
                cands.append(('s%g' % sc, w))
        for wn, w in cands:
            tvt = (w[:, None] * P).sum(0)
            for suff, p in (('', tvt),
                            ('_proj', np.asarray(R.apply_projection(hw, ev_idx, tvt), float))):
                lab = 'ENS_%s_%s%s' % (wn, est, suff)
                out['sse_' + lab] = float(np.sum((p - truth) ** 2))
                out['rmse_' + lab] = _rmse(p, truth)
    out['n_ens'] = len(ens.get('filt', []))
    return out


class EmCfg:
    """One emission calibration point.  `id` at tau=1 IS the incumbent's."""
    def __init__(self, emit='id', gsfix=False, sm=1, aff=False, tau=1.0):
        self.emit = emit; self.gsfix = bool(gsfix); self.sm = int(sm)
        self.aff = bool(aff); self.tau = float(tau)
        if emit == 'off':
            self.name = 'GRoff'
        elif emit in ('id', 'dl'):
            self.name = '%s.t%g' % (emit, tau)
        else:
            self.name = 'cal%s%s%s.t%g' % ('G' if gsfix else '-',
                                           ('S%d' % sm) if sm > 1 else '-',
                                           'A' if aff else '-', tau)

    def __repr__(self):
        return self.name


def parse_cfgs(spec, taus):
    """spec: comma list of emission bases; taus: comma list of temperatures.
    bases:  id            -> the incumbent emission verbatim
            calG          -> + gs fillna(0) bug fixed
            calGS<ft>     -> + lateral GR smoothed <ft>
            calGS<ft>A    -> + heel-fitted affine calibration
    """
    out = []
    for s in spec.split(','):
        s = s.strip()
        if not s:
            continue
        for t in taus:
            if s == 'id':
                out.append(EmCfg('id', tau=t)); continue
            if s == 'dl':
                out.append(EmCfg('dl', tau=t)); continue
            if s == 'off':                    # GR ablated; tau is meaningless
                if t == taus[0]:
                    out.append(EmCfg('off', tau=1.0))
                continue
            gsfix = 'G' in s
            aff = s.endswith('A')
            core = s[3:-1] if aff else s[3:]         # strip 'cal' and trailing A
            sm = int(''.join(ch for ch in core if ch.isdigit()) or 1)
            out.append(EmCfg('cal', gsfix=gsfix, sm=sm, aff=aff, tau=t))
    return out


PF_LABELS = ['pf_seed0', 'pf_seed1', 'pf_mean', 'pf_s3', 'pf_s5', 'pf_s8', 'pf_s12']


def mode_labels(args):
    return ['MODE_t%g_%s_s%g' % (th, wm, sc) for th in args.mode_thresh
            for sc in args.mode_scales for wm in ('cnt', 'eq')]


def all_labels(args):
    labs = ['ctrl'] + PF_LABELS + mode_labels(args)
    n_variant = 0
    for name in MODELS:
        if name not in args.models:
            continue
        for cfg in args.cfgs:
            for wf in args.widen:
                n_variant += 1
                key = '%s|%s%s' % (name, cfg.name, '' if wf == 1.0 else '|w%g' % wf)
                for est in (['filt', 'smooth'] + (['mode'] if args.mode else [])):
                    for suff in ('', '_proj'):
                        labs.append('%s|%s%s' % (key, est, suff))
    if n_variant > 1:
        for est in (['filt', 'smooth'] + (['mode'] if args.mode else [])):
            for wn in ['eq'] + ['s%g' % s for s in R.SELECTOR_SCALES]:
                for suff in ('', '_proj'):
                    labs.append('ENS_%s_%s%s' % (wn, est, suff))
    return labs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_wells', type=int, default=28)
    ap.add_argument('--n_seeds', type=int, default=128)
    ap.add_argument('--n_particles', type=int, default=500)
    ap.add_argument('--marker', default='ASTNU')
    ap.add_argument('--exclude_radius', type=float, default=500.0)
    ap.add_argument('--surf_smooth', type=float, default=200.0)
    ap.add_argument('--models', default='M0,M1')
    ap.add_argument('--emits', default='id',
                    help='emission bases: id | calG | calGS51 | calGS51A | dl (comma list)')
    ap.add_argument('--dl_npz', default='',
                    help='logC export from rogii_xattn_dl.py --export_only (enables emit=dl)')
    ap.add_argument('--taus', default='1',
                    help='emission temperatures (comma list). tau=1 + emit=id == the incumbent.')
    ap.add_argument('--rand_wells', type=int, default=0,
                    help='ALSO score this many RANDOM wells (the 28-well smoke is '
                         'tail-enriched 8/28 vs 72/773 and has fooled us before).')
    ap.add_argument('--rand_seed', type=int, default=0)
    ap.add_argument('--mode_thresh', default='0',
                    help='comma list of mode-clustering thresholds in ft (mean '
                         'predicted TVT over eval rows, single-linkage). 0 = every '
                         'seed is its own mode (=> the cnt weighting reproduces '
                         'blend_pf_seeds exactly: the GATE).')
    ap.add_argument('--mode_scales', default='3,5,8,12',
                    help='mode-level temperatures. The incumbent uses 3,5,8,12 by '
                         'accident; sweep WIDE in both directions -- the optimum has '
                         'no reason to sit where 500-particle luck put it. scale->0 '
                         'is the untempered posterior (argmax mode); scale->inf is '
                         'the unweighted mode average.')
    ap.add_argument('--clip', action='store_true',
                    help="apply the PF's TVT clip (typewell range +-100) as a hard "
                         "prior; the grid-HMM otherwise lacks it entirely")
    ap.add_argument('--widen', default='1',
                    help='comma list of factors scaling the process noise (VN,PN). '
                         '1 = the nominal model. The PF effectively runs WIDER than '
                         'nominal (RP=0.1/RR=0.001 jitter injected at every resample), '
                         'so this tests "the PF solves a wider model" against '
                         '"the seed blend hedges over modes".')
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
    ap.add_argument('--selftest_only', action='store_true')
    args = ap.parse_args()
    args.models = set(args.models.split(','))
    args.cfgs = parse_cfgs(args.emits, [float(t) for t in args.taus.split(',')])
    args.widen = [float(w) for w in args.widen.split(',') if w.strip()]
    args.mode_thresh = [float(x) for x in args.mode_thresh.split(',') if x.strip()]
    args.mode_scales = [float(x) for x in args.mode_scales.split(',') if x.strip()]
    args.dl = None
    if any(c.emit == 'dl' for c in args.cfgs):
        if not args.dl_npz:
            print('*** emit=dl requires --dl_npz ***'); sys.exit(1)
        z = np.load(args.dl_npz)
        args.dl = ({k[2:]: np.asarray(z[k], np.float32) for k in z if k.startswith('C_')},
                   {k[2:]: np.asarray(z[k], np.float64) for k in z if k.startswith('g_')})
        print('[dl] loaded %d learned cost volumes from %s'
              % (len(args.dl[0]), args.dl_npz), flush=True)

    print('=== EMISSION CALIBRATION SWEEP on the EXACT grid-HMM decoder ===', flush=True)
    print(__doc__.split('=== WHY')[0], flush=True)
    print('[cfgs] %d emission configs: %s' % (len(args.cfgs), args.cfgs), flush=True)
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
    smoke_set = set(wids)
    # A RANDOM subset, scored SEPARATELY.  The 28-well smoke is tail-enriched
    # (8/28 vs 72/773); a prior fusion experiment looked like 9.94 on it and was
    # 12.47 on the full 773.  Any config that only wins on the smoke is noise.
    rnd = []
    if args.rand_wells > 0:
        pool = [w for w in sorted(wells) if w not in smoke_set]
        rnd = list(np.random.default_rng(args.rand_seed).choice(
            pool, size=min(args.rand_wells, len(pool)), replace=False))
        wids = wids + rnd
    rnd_set = set(rnd)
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
                    for k, v in r.items()} for r in res], open(args.out_json, 'w'), indent=1)
        print('wrote ' + args.out_json, flush=True)

    # ---- GATE: our ctrl IS the incumbent (R.* verbatim) -> must equal saved ---
    d = np.array([abs(r['rmse_ctrl'] - r['base']) for r in res if np.isfinite(r.get('base', np.nan))])
    print('\n=== GATE: ctrl vs the saved incumbent pool ===')
    if len(d):
        print('   n=%d  max|drmse|=%.3e  %s' % (len(d), d.max(),
              'OK' if d.max() < 1e-9 else '*** HARNESS BROKEN - DO NOT TRUST NUMBERS ***'))

    smoke = [r for r in res if r['wid'] in smoke_set]
    rndr = [r for r in res if r['wid'] in rnd_set]
    tail = [r for r in smoke if r['rmse_ctrl'] > TAIL_THRESH]
    good = [r for r in smoke if r['rmse_ctrl'] <= TAIL_THRESH]

    def pooled(rs, lab):
        n = sum(r['n_ev'] for r in rs if np.isfinite(r.get('sse_' + lab, np.nan)))
        s = sum(r['sse_' + lab] for r in rs if np.isfinite(r.get('sse_' + lab, np.nan)))
        return float(np.sqrt(s / n)) if n else np.nan

    # ---- GATE 2: emit=id, tau=1 IS the hand-made emission -> must reproduce
    # rogii_gridhmm's published numbers.  If this drifts, the sweep is worthless.
    print('\n=== GATE 2: the id.t1 emission must reproduce rogii_gridhmm ===')
    print('    published (same 28 wells, prior agent):  M0/M1 hand emission')
    print('      grid-HMM hand-made emission: ALL 15.73 | TAIL 23.27 | GOOD 11.22')
    for name in sorted(args.models):
        l = '%s|id.t1|smooth_proj' % name
        if ('sse_' + l) in (res[0] if res else {}):
            print('    %-24s ALL %7.4f | TAIL %7.4f | GOOD %7.4f'
                  % (l, pooled(smoke, l), pooled(tail, l), pooled(good, l)))

    print('\n=== SMOKE: %d wells (TAIL-ENRICHED: %d tail / %d good) ==='
          % (len(smoke), len(tail), len(good)))
    print('    The smoke is 8/28 tail vs 72/773 in reality => pooled RMSE is NOT')
    print('    comparable to the 773-well 10.1420.  Compare ONLY against ctrl here.')
    print('    Reference (prior agents, SAME 28 wells):')
    print('      ctrl (incumbent PF): ALL 17.7728 | TAIL 31.4661 | GOOD 6.0950')
    print('      grid-HMM hand emis:  ALL 15.73   | TAIL 23.27   | GOOD 11.22')
    print('    *** THE NUMBER THAT DECIDES: GOOD vs 6.0950 ***')
    hdr = ('   %-26s %9s %9s %9s %9s   %-10s %9s'
           % ('config', 'ALL', 'TAIL', 'GOOD', 'dGOOD', 'good_worse', 'RAND'))
    print('\n' + hdr)
    p0 = pooled(smoke, 'ctrl'); g0 = pooled(good, 'ctrl')
    print('   %-26s %9.4f %9.4f %9.4f %9s   %-10s %9.4f'
          % ('ctrl (incumbent PF)', p0, pooled(tail, 'ctrl'), g0, '-', '-',
             pooled(rndr, 'ctrl') if rndr else np.nan))
    rows = []
    for l in labs[1:]:
        gw = sum(1 for r in good if np.isfinite(r.get('rmse_' + l, np.nan))
                 and r['rmse_' + l] > r['rmse_ctrl'] + 1e-9)
        rows.append((l, pooled(smoke, l), pooled(tail, l), pooled(good, l),
                     gw, pooled(rndr, l) if rndr else np.nan))
    for l, a, t, g, gw, rr in rows:
        print('   %-26s %9.4f %9.4f %9.4f %+9.4f   %-10s %9.4f'
              % (l, a, t, g, g - g0, '%d/%d' % (gw, len(good)), rr), flush=True)

    # ---- WHAT IS THE EXACT DECODER ACTUALLY COMPETING WITH? ----------------
    print('\n=== DECOMPOSITION OF ctrl: is the incumbent ONE model, or an ENSEMBLE? ===')
    print('    The exact grid-HMM computes the posterior mean of ONE model.  If a')
    print('    SINGLE PF (pf_seed0) scores like the HMM and only the 128-seed BLEND')
    print('    scores 6.09, then the gap E4 attributed to the EMISSION is really the')
    print('    SEED ENSEMBLE, and "the grid-HMM solves the incumbent\'s own model')
    print('    exactly" is FALSE -- they are different ESTIMATORS, not one model')
    print('    solved two ways.')
    print('    (all rows below carry the SAME projection as ctrl)')
    FULL = len(smoke) > 100
    if FULL:
        # On the FULL 773 the ALL column IS the competition metric: pooled RMSE
        # over every predicted row of every well, directly comparable to the
        # incumbent's 10.1420.  No tail-enrichment caveat applies here.
        nrow = sum(r['n_ev'] for r in smoke)
        print('   *** FULL %d WELLS, %d predicted rows: the ALL column IS the'
              ' competition metric (incumbent = 10.1420) ***' % (len(smoke), nrow))
        print('   TAIL/GOOD split is by ctrl RMSE > %g (row-weighted pooled).' % TAIL_THRESH)
    print('   %-14s %9s %9s %9s %9s %9s' % ('estimator', 'ALL', 'TAIL', 'GOOD', 'RAND', 'dALL'))
    c_all = pooled(smoke, 'ctrl')
    for l in ['pf_seed0', 'pf_seed1', 'pf_mean', 'pf_s3', 'pf_s5', 'pf_s8', 'pf_s12', 'ctrl']:
        print('   %-14s %9.4f %9.4f %9.4f %9.4f %+9.4f'
              % (l, pooled(smoke, l), pooled(tail, l), pooled(good, l),
                 pooled(rndr, l) if rndr else np.nan, pooled(smoke, l) - c_all))
    if FULL:
        best = min(['pf_mean', 'pf_s3', 'pf_s5', 'pf_s8', 'pf_s12', 'ctrl'],
                   key=lambda l: pooled(smoke, l))
        print('\n   *** VERDICT: best pooled over the FULL %d = %s at %.4f (ctrl %.4f).  %s'
              % (len(smoke), best, pooled(smoke, best), c_all,
                 'A SIMPLER BLEND BEATS THE FULL INCUMBENT STACK.' if best != 'ctrl'
                 else 'The full stack is NOT hurting; the 20-well RAND signal was noise.'))
    ssd = [r['pf_seed_sd'] for r in res if 'pf_seed_sd' in r]
    if ssd:
        print('   mean per-station SD ACROSS THE 128 SEEDS: %.3f ft  <- if this is'
              ' large, each seed is a DIFFERENT mode and the blend is a mode average'
              % np.mean(ssd))

    # ---- MODE-LEVEL TEMPERING ---------------------------------------------
    ml = [l for l in mode_labels(args) if ('sse_' + l) in (res[0] if res else {})]
    if ml:
        print('\n=== MODE-LEVEL TEMPERING (the deliberate version of the accident) ===')
        print('    OBJECT: distinct global TRAJECTORIES (the PF\'s 128 mode-collapsed')
        print('    seed paths), clustered by mean predicted TVT, re-weighted by')
        print('    exp(ll_k/scale).  NOT per-station marginal peaks -- those are not')
        print('    paths.  And NOT exact posterior samples: averaging those converges')
        print('    to the posterior MEAN, which is the ~10 wall we already measured.')
        print('      cnt = w_k ~ sum_members exp(ll/s)  -> how many seeds got lucky')
        print('      eq  = w_k ~ max_members exp(ll/s)  -> the mode\'s EVIDENCE alone')
        for th in args.mode_thresh:
            k = 'nmode_t%g' % th
            v = [r[k] for r in res if k in r]
            if v:
                print('    thresh %-5g -> %.1f modes/well (median %.0f) from 128 seeds'
                      % (th, np.mean(v), np.median(v)))
        # ---- GATE 3: thresh=0 + cnt IS blend_pf_seeds, so it must reproduce pf_s*
        print('\n   GATE 3: thresh=0 + cnt must EQUAL pf_s{scale} (it is the same')
        print('           operation re-expressed).  If it does not, the mode machinery')
        print('           is not what the incumbent does and nothing below is meaningful.')
        ok3 = True
        for sc in args.mode_scales:
            l = 'MODE_t0_cnt_s%g' % sc
            p = 'pf_s%g' % sc
            if ('sse_' + l) in res[0] and ('sse_' + p) in res[0]:
                d = max(abs(r['rmse_' + l] - r['rmse_' + p]) for r in res)
                ok3 &= d < 1e-9
                print('           scale %-4g  max|drmse| = %.3e  %s'
                      % (sc, d, 'OK' if d < 1e-9 else '*** MISMATCH ***'))
        if not ok3:
            print('           *** GATE 3 FAILED -- DO NOT TRUST THE MODE NUMBERS ***')
        print('\n   %-24s %9s %9s %9s %9s %9s'
              % ('config', 'ALL', 'TAIL', 'GOOD', 'dGOOD', 'RAND'))
        print('   %-24s %9.4f %9.4f %9.4f %9s %9.4f'
              % ('ctrl (incumbent)', p0, pooled(tail, 'ctrl'), g0, '-',
                 pooled(rndr, 'ctrl') if rndr else np.nan))
        best_m = None
        for l in ml:
            a, t, g = pooled(smoke, l), pooled(tail, l), pooled(good, l)
            rr = pooled(rndr, l) if rndr else np.nan
            print('   %-24s %9.4f %9.4f %9.4f %+9.4f %9.4f' % (l, a, t, g, g - g0, rr))
            if np.isfinite(g) and (best_m is None or g < best_m[1]):
                best_m = (l, g, rr)
        if best_m:
            print('\n   best MODE cfg on GOOD: %s = %.4f vs ctrl %.4f  => %s'
                  % (best_m[0], best_m[1], g0,
                     '*** BEATS ctrl ***' if best_m[1] < g0 else 'does NOT beat ctrl'))
            print('   (smoke-selected; MUST be confirmed on the FULL 773 before belief)')

    # ---- ENSEMBLE OF EXACT POSTERIORS -------------------------------------
    er = [x for x in rows if x[0].startswith('ENS_')]
    if er:
        n_ens = int(np.median([r.get('n_ens', 0) for r in res]))
        print('\n=== ENSEMBLE OF EXACT POSTERIORS over %d VARIED models ===' % n_ens)
        print('    The incumbent hedges by ACCIDENT: 128 noisy PFs of ONE model, each')
        print('    collapsing to a different mode (seed spread 3.67 ft).  That crude')
        print('    mixture (GOOD 7.05) beats the EXACT posterior mean of the same')
        print('    model (GOOD 11.22) -- which PROVES the model is misspecified and')
        print('    that the payoff is HEDGING, not representation.  So hedge on')
        print('    PURPOSE: average exact posteriors over models varied along the axes')
        print('    we MEASURED (gs 38.6 vs the fillna(0)-fixed 13.4, tau, 51ft GR')
        print('    smoothing, heel affine, rate-reversion 0 vs surface gradient).')
        print('    TARGETS:  ctrl GOOD %.4f  |  ctrl RAND %.4f  |  ctrl ALL %.4f'
              % (g0, pooled(rndr, 'ctrl') if rndr else np.nan, p0))
        print('   %-26s %9s %9s %9s %9s %9s'
              % ('config', 'ALL', 'TAIL', 'GOOD', 'dGOOD', 'RAND'))
        for l, a, t, g, gw, rr in er:
            print('   %-26s %9.4f %9.4f %9.4f %+9.4f %9.4f' % (l, a, t, g, g - g0, rr))
        be = min([x for x in er if np.isfinite(x[3])], key=lambda x: x[3], default=None)
        if be:
            print('\n   best ENS on GOOD: %s = %.4f vs ctrl %.4f  => %s'
                  % (be[0], be[3], g0,
                     '*** BEATS ctrl ***' if be[3] < g0 else 'does NOT beat ctrl'))

    # ---- THE HEADLINE ------------------------------------------------------
    fin = [x for x in rows if np.isfinite(x[3])]
    print('\n=== HEADLINE: does ANY emission calibration beat ctrl GOOD = %.4f? ===' % g0)
    if fin:
        best = min(fin, key=lambda x: x[3])
        print('   best GOOD: %-26s GOOD %.4f  (dGOOD %+.4f)  ALL %.4f  TAIL %.4f  RAND %.4f'
              % (best[0], best[3], best[3] - g0, best[1], best[2], best[5]))
        print('   VERDICT (GOOD): %s' % ('*** BEATS ctrl ***' if best[3] < g0
                                         else 'does NOT beat ctrl -- emission calibration is NOT enough'))
        bt = min(fin, key=lambda x: x[1])
        print('   best ALL : %-26s ALL  %.4f  TAIL %.4f  GOOD %.4f  RAND %.4f'
              % (bt[0], bt[1], bt[2], bt[3], bt[5]))
        if rndr:
            fr = [x for x in fin if np.isfinite(x[5])]
            if fr:
                br = min(fr, key=lambda x: x[5])
                print('   best RAND: %-26s RAND %.4f  (ctrl RAND %.4f)   <- the honest, '
                      'NON-tail-enriched read'
                      % (br[0], br[5], pooled(rndr, 'ctrl')))
                print('   agreement smoke-GOOD vs RAND best config: %s'
                      % ('YES' if br[0] == best[0] else
                         'NO -- "%s" wins GOOD but "%s" wins RAND => SUSPECT OVERFIT' % (best[0], br[0])))

    print('\n=== per-well RMSE (smoke only) ===')
    print('   %-10s %8s %8s %s' % ('well', 'ctrl', 'surfRMSE', ' '.join('%10s' % l[-10:] for l in labs[1:])))
    for r in sorted(smoke, key=lambda r: -r['rmse_ctrl']):
        print('   %-10s %8.3f %8.2f %s'
              % (r['wid'], r['rmse_ctrl'], r.get('surf_rmse', np.nan),
                 ' '.join('%10.3f' % r.get('rmse_' + l, np.nan) for l in labs[1:])))

    em = [r[k] for r in res for k in r if k.startswith('edge_')]
    print('\n[diag] mean posterior mass in the outer 2 R bins: %.2e (must be ~0; if not,'
          ' widen --r_max)' % (np.mean(em) if em else np.nan))
    print('[diag] gs incumbent med %.2f -> gs_fix med %.2f (ratio %.2f); affine gain med %.3f'
          % (np.median([r['gs'] for r in res]), np.median([r['gs_fix'] for r in res]),
             np.median([r['gs'] / r['gs_fix'] for r in res]),
             np.median([r['aff_gain'] for r in res])))
    tc = np.mean([r['t_ctrl'] for r in res])
    tk = [k for k in res[0] if k.startswith('t_') and k != 't_ctrl']
    if tk:
        print('[time] hmm: %.1fs/well/cfg   (ctrl PF: %.1fs/well)'
              % (np.mean([r[k] for r in res for k in tk if k in r]), tc))
    print('\n[total] %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
