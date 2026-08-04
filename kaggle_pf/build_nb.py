"""Generate the self-contained Kaggle notebook `kaggle_pf_submission.ipynb`.

The notebook code is fully VENDORED (the ROGII particle-filter selector +
structural projection "B_sel_proj" pipeline is copied verbatim from
`src/tvt/rogii_repro.py`, commit 4c416b4). No dataset upload is needed.

This builder also emits `_flat_test.py` -- the exact same code cells concatenated
into one runnable script -- so our offline test runs byte-identical logic.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------- #
# CELL 0 -- markdown header
# ---------------------------------------------------------------------------- #
CELL0_MD = r"""# ROGII Wellbore TVT -- Particle-Filter Selector + Structural Projection (self-contained)

**What this does.** For every eval-zone row of each **test** well it predicts the
True Vertical Thickness (`TVT`) with the reproduced ROGII **"B_sel_proj"**
pipeline, then writes `/kaggle/working/submission.csv` (`id,tvt`).

**Method (per-well, no training, no external model).** Everything is computed
from a single well's OWN visible heel (`TVT_input`) plus its OWN typewell log
(`TVT,GR`):
1. **Selector** `T^S`: a likelihood-weighted particle-filter ensemble over GR
   value-matching (128 seeds x 500 particles, blended across GR-noise scales) plus
   a 14-config GR beam search, combined by a well-code-selected variant.
2. **Structural projection** `T^P`: a robust degree-4 polynomial fit of the
   structural surface `U = TVT + Z` vs normalized MD over the eval suffix,
   blended 0.75 onto the selector.

`B_sel_proj` = projection applied to the selector anchor. Reproduced pooled CV
RMSE = **10.14** (773 wells).

**Self-contained -- NO dataset upload needed.** All pipeline code is vendored into
the cells below. The only Kaggle input you add is the **competition dataset**
(`train/`, `test/`, `sample_submission.csv`). Wells are found by globbing
`**/*__horizontal_well.csv` under `/kaggle/input` and classified TRAIN vs TEST by
the presence of a `TVT` column. This method only uses the TEST wells + their
typewells (train wells are ignored).

**Dependencies:** `numpy`, `pandas`, `scipy` (`joblib` optional, only to
parallelize the 3 wells -- falls back to sequential if absent). All preinstalled
on Kaggle. **Internet: OFF.** No pip installs.

**Runtime:** ~1-2 min/well single-threaded; the 3 test wells run in parallel when
`joblib` is present (~1-2 min total).

Run All, then submit `submission.csv`.
"""

# ---------------------------------------------------------------------------- #
# CELL 1 -- imports, config, VENDORED pipeline (verbatim from rogii_repro.py)
# ---------------------------------------------------------------------------- #
CELL1 = r'''# =========================================================================== #
# Setup + VENDORED "B_sel_proj" pipeline (copied verbatim from the reproduction
# src/tvt/rogii_repro.py, commit 4c416b4). Self-contained: numpy/pandas/scipy only.
# =========================================================================== #
import os, sys, glob, time, traceback
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# INPUT_ROOT / WORKING_DIR are overridable via env so this notebook can be run as
# a plain script against a simulated /kaggle/input tree (used by our offline test).
# On real Kaggle the defaults are correct and no env vars are set.
INPUT_ROOT  = os.environ.get("KAGGLE_INPUT_ROOT", "/kaggle/input")
WORKING_DIR = os.environ.get("KAGGLE_WORKING", "/kaggle/working")
os.makedirs(WORKING_DIR, exist_ok=True)

# Production profile that reproduced B_sel_proj CV=10.14 (seeds=128, particles=500).
# Overridable via env only for fast smoke-testing; leave at defaults for the real run.
N_SEEDS     = int(os.environ.get("ROGII_N_SEEDS", "128"))
N_PARTICLES = int(os.environ.get("ROGII_N_PARTICLES", "500"))
# 0 => auto (min(#test wells, cpu_count)); 1 => force sequential.
N_JOBS_ENV  = int(os.environ.get("ROGII_JOBS", "0"))

print(f"INPUT_ROOT  = {INPUT_ROOT}")
print(f"WORKING_DIR = {WORKING_DIR}")
print(f"config: N_SEEDS={N_SEEDS} N_PARTICLES={N_PARTICLES}")

# --------------------------------------------------------------------------- #
# Config constants (rogii_repro.py CODE 6 / 11) -- production profile
# --------------------------------------------------------------------------- #
SP45_PROJECTION_DEGREE = 4
SP45_PROJECTION_BLEND_WEIGHT = 0.75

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


# --------------------------------------------------------------------------- #
# Particle filter  (rogii_repro.py CODE 11 -- verbatim)
# --------------------------------------------------------------------------- #
def run_particle_filter(hw, tw, n_particles=500, seed=42):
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
    ls = last_tvt + last_Z
    pos = ls + 4.5 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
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
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = pos - z_v[i]
        tvt_p = np.clip(tvt_p, tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos = tvt_p + z_v[i]

        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d**2, 600.))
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


def run_pf_lik_ensemble_scales(hw, tw, scales=SELECTOR_SCALES, n_particles=500, n_seeds=128):
    preds = []
    liks = []
    for s in range(n_seeds):
        p, ll = run_particle_filter(hw, tw, n_particles=n_particles, seed=s)
        preds.append(p)
        liks.append(ll)
    pred_arr = np.stack(preds, 0)
    liks = np.array(liks)
    liks_n = liks - liks.max()
    out = {}
    for scale in scales:
        weights = np.exp(liks_n / float(scale))
        weights /= weights.sum()
        out[f'pf_scale_{scale:g}'] = (weights[:, None] * pred_arr).sum(0)
    out['pf_mean'] = pred_arr.mean(0)
    return out


# --------------------------------------------------------------------------- #
# Beam search (rogii_repro.py CODE 11 -- verbatim)
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# Selector variant logic (rogii_repro.py CODE 11/12 -- verbatim, bimodal OFF)
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# Structural projection on U = TVT + Z  (rogii_repro.py CODE 30 -- verbatim)
# --------------------------------------------------------------------------- #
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
    """Project the anchor trajectory over the suffix (eval rows). Verbatim CODE 30."""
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

print("[vendored] B_sel_proj pipeline loaded (PF selector + structural projection).")
'''

# ---------------------------------------------------------------------------- #
# CELL 2 -- locate competition data (glob, classify train/test), sample_submission
# ---------------------------------------------------------------------------- #
CELL2 = r'''# =========================================================================== #
# Locate the competition data. Robust to any input layout: glob every horizontal
# well CSV and classify TRAIN (has `TVT` column) vs TEST (no `TVT`). This method
# only needs the TEST wells + their typewells.
# =========================================================================== #
HZ_COLS = ["MD", "X", "Y", "Z", "GR", "TVT_input"]

def _wid(path):
    return os.path.basename(path).split("__")[0]

def _tw_for(hz_path):
    return os.path.join(os.path.dirname(hz_path), f"{_wid(hz_path)}__typewell.csv")

hz_all = sorted(glob.glob(os.path.join(INPUT_ROOT, "**", "*__horizontal_well.csv"), recursive=True))
assert hz_all, f"No *__horizontal_well.csv found under {INPUT_ROOT}. Is the competition dataset added?"

def _cols(path):
    return set(pd.read_csv(path, nrows=0).columns)

train_hz, test_hz = [], []
for p in hz_all:
    (train_hz if "TVT" in _cols(p) else test_hz).append(p)

train_dirs = sorted({os.path.dirname(p) for p in train_hz})
test_dirs  = sorted({os.path.dirname(p) for p in test_hz})
print(f"train wells: {len(train_hz)}  (dirs: {train_dirs})   [ignored by this method]")
print(f"test  wells: {len(test_hz)}   (dirs: {test_dirs})")
assert test_hz, "No TEST wells found (a test well is a horizontal_well.csv WITHOUT a TVT column)."
# Every test well must have a typewell alongside it.
_missing_tw = [_wid(p) for p in test_hz if not os.path.exists(_tw_for(p))]
assert not _missing_tw, f"Missing typewell CSV for test wells: {_missing_tw}"

samp_matches = sorted(glob.glob(os.path.join(INPUT_ROOT, "**", "sample_submission.csv"), recursive=True))
SAMPLE_PATH = samp_matches[0] if samp_matches else None
print(f"sample_submission = {SAMPLE_PATH}")
'''

# ---------------------------------------------------------------------------- #
# CELL 3 -- per-well predictor + run over test wells (parallel, fallback-safe)
# ---------------------------------------------------------------------------- #
CELL3 = r'''# =========================================================================== #
# Predict every TEST well with B_sel_proj. Each well is fully exception-safe:
# the eval-row id set is derived FIRST from the raw CSV, so even if the pipeline
# errors we still emit that well's complete id set with a persistence (last-known
# TVT) fallback. One bad well can never abort or truncate the submission.
# =========================================================================== #
def _load_hw_tw(hz_path):
    """Replicate the reproduction's load_well: sort by MD, reset index, keep the
    6-col feature whitelist for the horizontal; typewell -> [TVT,GR] dropna+sort."""
    hz = pd.read_csv(hz_path).sort_values("MD").reset_index(drop=True)
    hw = hz[[c for c in HZ_COLS if c in hz.columns]].copy()
    for c in HZ_COLS:
        if c not in hw.columns:
            hw[c] = np.nan
    hw = hw[HZ_COLS]
    tw = (pd.read_csv(_tw_for(hz_path))[["TVT", "GR"]]
            .dropna(subset=["GR"]).sort_values("TVT").reset_index(drop=True))
    return hw, tw

def _b_sel_proj(hw, tw, ev_idx, n_seeds, n_particles):
    kn = hw[hw['TVT_input'].notna()]
    last_tvt = float(kn['TVT_input'].iloc[-1])
    pf_by_scale = run_pf_lik_ensemble_scales(hw, tw, n_particles=n_particles, n_seeds=n_seeds)
    tvt_beam = run_beam_ensemble(hw, tw)
    _, variant, _, _ = selector_well_code(hw)
    tvt_selector = apply_selector_variant(variant, pf_by_scale, tvt_beam, last_tvt)
    sel_ev = np.asarray(tvt_selector, dtype=float)[ev_idx]
    proj = apply_projection(hw, ev_idx, sel_ev)
    return np.asarray(proj, dtype=float), variant

def process_test_well(hz_path, n_seeds, n_particles):
    wid = _wid(hz_path)
    t0 = time.time()
    # id set + persistence come from the raw CSV, independent of the pipeline.
    hz_raw = pd.read_csv(hz_path).sort_values("MD").reset_index(drop=True)
    tvt_in = hz_raw["TVT_input"].to_numpy(float)
    ev_idx = np.nonzero(np.isnan(tvt_in))[0]
    valid = np.nonzero(np.isfinite(tvt_in))[0]
    persistence = float(tvt_in[valid.max()]) if valid.size else 0.0
    tw_range = None
    try:
        hw, tw = _load_hw_tw(hz_path)
        tvals = tw["TVT"].to_numpy(float); tvals = tvals[np.isfinite(tvals)]
        if tvals.size:
            tw_range = (float(tvals.min()), float(tvals.max()))
        if ev_idx.size == 0:
            return dict(wid=wid, rows=ev_idx, vals=np.array([], float), status="ok",
                        variant="(no eval rows)", reason="", tw_range=tw_range, secs=time.time()-t0)
        vals, variant = _b_sel_proj(hw, tw, ev_idx, n_seeds, n_particles)
        if vals.shape[0] != ev_idx.shape[0]:
            raise ValueError(f"pred len {vals.shape[0]} != n_eval {ev_idx.shape[0]}")
        if not np.isfinite(vals).all():
            raise ValueError(f"{int((~np.isfinite(vals)).sum())} non-finite predictions")
        return dict(wid=wid, rows=ev_idx, vals=vals, status="ok",
                    variant=variant, reason="", tw_range=tw_range, secs=time.time()-t0)
    except Exception as e:
        vals = np.full(ev_idx.shape[0], persistence, float)
        return dict(wid=wid, rows=ev_idx, vals=vals, status="fallback",
                    variant="", reason=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
                    tw_range=tw_range, secs=time.time()-t0)

test_hz_sorted = sorted(test_hz, key=_wid)

# Parallelize the (few) test wells if joblib is present; robust sequential fallback.
if N_JOBS_ENV == 1:
    n_jobs = 1
else:
    n_jobs = max(1, min(len(test_hz_sorted), (os.cpu_count() or 1)))
    if N_JOBS_ENV > 1:
        n_jobs = min(N_JOBS_ENV, len(test_hz_sorted))

results = None
if n_jobs > 1:
    try:
        from joblib import Parallel, delayed
        print(f"[run] joblib Parallel over {len(test_hz_sorted)} test wells, n_jobs={n_jobs} ...")
        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(process_test_well)(p, N_SEEDS, N_PARTICLES) for p in test_hz_sorted)
    except Exception as e:
        print(f"[run] joblib parallel unavailable/failed ({type(e).__name__}: {e}) -> sequential.")
        results = None
if results is None:
    print(f"[run] sequential over {len(test_hz_sorted)} test wells ...")
    results = [process_test_well(p, N_SEEDS, N_PARTICLES) for p in test_hz_sorted]

per_well = {}
tw_ranges = {}
n_fallback = 0
for r in sorted(results, key=lambda d: d["wid"]):
    per_well[r["wid"]] = (r["rows"], r["vals"])
    if r["tw_range"] is not None:
        tw_ranges[r["wid"]] = r["tw_range"]
    if r["status"] == "fallback":
        n_fallback += 1
        print(f"  {r['wid']}: PREDICTION FAILED -> persistence fallback "
              f"({len(r['rows'])} rows) [{r['secs']:.1f}s]. Reason: {r['reason'].splitlines()[0]}")
        print(r["reason"])
    else:
        v = r["vals"]
        rng_s = f"TVT[{float(v.min()):.2f}, {float(v.max()):.2f}]" if v.size else "no eval rows"
        print(f"  {r['wid']}: {len(r['rows'])} rows  {rng_s}  variant={r['variant']} [{r['secs']:.1f}s]")

print(f"\npredicted {len(per_well)} wells ({n_fallback} used the persistence fallback).")
'''

# ---------------------------------------------------------------------------- #
# CELL 4 -- build, validate, write submission.csv
# ---------------------------------------------------------------------------- #
CELL4 = r'''# =========================================================================== #
# Build, validate, and write /kaggle/working/submission.csv (id = "{well}_{row}").
# =========================================================================== #
ids, tvts = [], []
for wid in sorted(per_well):
    rows, vals = per_well[wid]
    rows = np.asarray(rows); vals = np.asarray(vals, float)
    assert rows.shape[0] == vals.shape[0], f"{wid}: rows/vals length mismatch"
    ids.extend(f"{wid}_{int(rr)}" for rr in rows)
    tvts.extend(float(v) for v in vals)
df = pd.DataFrame({"id": ids, "tvt": tvts})
out_path = os.path.join(WORKING_DIR, "submission.csv")

# Hard guarantees: unique ids, no NaN/inf, and -- if sample_submission exists --
# an EXACT id-set match.
sub_ids = df["id"].to_numpy()
assert len(sub_ids) == len(set(sub_ids)), "duplicate ids in submission"
tvt_arr = df["tvt"].to_numpy(float)
assert np.isfinite(tvt_arr).all(), f"{int((~np.isfinite(tvt_arr)).sum())} non-finite tvt values"

if SAMPLE_PATH is not None:
    sample_df = pd.read_csv(SAMPLE_PATH)
    samp_ids = set(sample_df["id"].to_numpy())
    have_ids = set(sub_ids)
    missing = samp_ids - have_ids
    extra = have_ids - samp_ids
    assert not missing and not extra, (
        f"id-set mismatch: {len(missing)} missing, {len(extra)} extra "
        f"(sample {len(samp_ids)} vs submission {len(have_ids)})")
    id_match = "PASS"
else:
    sample_df = None
    id_match = "N/A (no sample_submission.csv found)"

df.to_csv(out_path, index=False)

print("\n===== SUBMISSION SUMMARY =====")
print(f"wrote {out_path}: {len(df)} rows across {len(per_well)} wells")
if sample_df is not None:
    print(f"id-set match vs sample_submission: {id_match} ({len(sample_df)} sample ids)")
else:
    print(f"id-set match vs sample_submission: {id_match}")
print(f"global TVT range: [{tvt_arr.min():.2f}, {tvt_arr.max():.2f}]  (no NaN/inf)")
print(f"wells using persistence fallback: {n_fallback}")
# Per-well typewell-range check (WARN only -- a benign excursion must not fail the
# user's one real submission).
well_col = df["id"].str.rsplit("_", n=1).str[0]
for wid in sorted(per_well):
    sub = df.loc[well_col == wid, "tvt"].to_numpy(float)
    if sub.size == 0:
        continue
    if wid in tw_ranges:
        lo, hi = tw_ranges[wid]
        flag = "OK" if (sub.min() >= lo and sub.max() <= hi) else "WARN out-of-typewell-range"
        print(f"  {wid}: n={sub.size:6d}  TVT[{sub.min():.2f}, {sub.max():.2f}]  "
              f"typewell[{lo:.2f}, {hi:.2f}]  {flag}")
    else:
        print(f"  {wid}: n={sub.size:6d}  TVT[{sub.min():.2f}, {sub.max():.2f}]")
print("\nDONE -- submit this submission.csv.")
'''

CODE_CELLS = [CELL1, CELL2, CELL3, CELL4]


def _src_lines(text):
    # nbformat stores source as a list of lines each ending in \n (except last).
    lines = text.splitlines(keepends=True)
    return lines


def build_notebook():
    cells = []
    cells.append({
        "cell_type": "markdown", "metadata": {}, "source": _src_lines(CELL0_MD),
    })
    for code in CODE_CELLS:
        cells.append({
            "cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": _src_lines(code.strip("\n") + "\n"),
        })
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    out = os.path.join(HERE, "kaggle_pf_submission.ipynb")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("wrote", out)


def build_flat_test():
    """Concatenate the code cells into one runnable script (identical logic)."""
    flat = "# AUTO-GENERATED from kaggle_pf_submission.ipynb code cells. Do not edit.\n\n"
    flat += "\n\n".join(c.strip("\n") for c in CODE_CELLS) + "\n"
    out = os.path.join(HERE, "_flat_test.py")
    with open(out, "w", encoding="utf-8") as f:
        f.write(flat)
    print("wrote", out)


if __name__ == "__main__":
    build_notebook()
    build_flat_test()
