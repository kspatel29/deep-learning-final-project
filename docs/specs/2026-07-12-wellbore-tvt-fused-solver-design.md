# ROGII Wellbore Geology (TVT) Prediction — Solution Design

**Date:** 2026-07-12
**Status:** Approved direction (converged with user + independent Fable review + independent data verification)
**Goal:** Top-of-leaderboard pooled RMSE (target < ~4.86 ft) on the ROGII TVT prediction competition, and a meaningful DL contribution for GaTech CS7643.

---

## 1. Problem

Each horizontal well is a sequence along measured depth (MD), ~5,300 rows. Up to the **Prediction Start (PS)** point the true **TVT** (true vertical thickness = stratigraphic depth, feet) is given (`TVT_input`); beyond PS (the *evaluation zone*, ~3,800 rows) it must be predicted. Each horizontal is paired with a **typewell** (a reference vertical log: GR vs TVT). Features available at inference: `MD, X, Y, Z, GR, TVT_input` + the typewell. **Metric: pooled RMSE of (true − predicted) TVT over every predicted foot, all wells combined.**

## 2. Verified data facts (drive every design choice)

All verified directly against the data on 2026-07-12 (scripts in scratchpad):

1. **TVT is a 2D structural surface, exactly.** `TVT = (formation_top − Z) + per-well const` to ~0.0065 ft; all 6 tops parallel. ⇒ target is one elevation surface `F(X,Y)` sampled by each well path; train wells give exact samples of `F` everywhere they went.
2. **Metric is tail-dominated.** Per-well persistence RMSE spans 1.1→70.6 ft. A minority of catastrophically mis-correlated wells dominate the score. **Catastrophe-avoidance > polishing easy wells.**
3. **TVT is non-monotonic along MD** (~32% of steps against trend). ⇒ monotonic DTW is wrong; use windowed normalized cross-correlation (NCC).
4. **~16% of wells contain >3 ft/step jumps** (faults / interpreter re-picks). Labels are human interpretations with discrete breaks.
5. **Leakage guard.** Formation tops = target in other coordinates; test lacks them. Never use same-well tops as features. DO use *other* train wells' tops/TVT for the spatial prior.
6. **PS fraction varies 0.14–0.65.** Augmentation and validation must span this.
7. **Visible test = train wells with target columns stripped.** Real test hidden; treat as code-competition rerun (no per-well hand-tuning; inference-time optimization OK).

**To validate early (hypotheses):** whether hidden test wells are spatially interleaved with train (⇒ CV scheme); value of "tortuosity" feature (public toolkit reports ~−0.107 RMSE).

## 3. Core insight & approach

This is an **alignment/decoding problem** (shape of stereo-disparity matching / HMM decoding): find the TVT path that best aligns the lateral GR to a reference log under a dip-smoothness prior with rare jumps. The proven pattern is **cost-volume + global dynamic-programming decode, with DL as the scorer/refiner** — not a per-foot seq2seq regressor (which makes ~3,800 local guesses, accumulates drift, and can't represent jumps).

### Architecture (fused solver)

- **Data/CV harness + leakage guard.** Load wells; strict feature whitelist; group-aware splits.
- **Per-well GR affine calibration.** Lateral and typewell GR need per-well gain/offset alignment; fit on the pre-PS section where the true TVT↔GR correspondence is known.
- **Spatial structural prior `F(X,Y)`.** Kriging/GP (with dip trend + anisotropy) fit from *all other* train wells' TVT samples; gives a prior TVT trajectory per test well + a catastrophe-limiting fallback. Leave-one-pad-out to keep it honest.
- **Cost volume.** Per well, a TVT corridor (bounded by the verified typewell-TVT range) × MD, discretized (~0.25 ft bins). Unary cost per (MD, TVT candidate) = multi-scale NCC of calibrated lateral GR vs typewell GR(TVT) + NCC vs the well's own high-res pre-PS GR self-reference + spatial-prior deviation penalty.
- **Global decode.** Viterbi/DP over the corridor: transition cost = dip-smoothness prior (fit from train dip statistics, spatially conditioned) + a rare **jump state** for faults/re-picks. Output the **posterior mean** over paths (RMSE-optimal), not the MAP path; forward-backward marginals give per-foot uncertainty.
- **DL refiner (the meaningful-DL core).** A CNN refines the 2D cost volume (correct inductive bias, replaces cross-attention); learned transition/dip priors; a **confidence head** that gates blending toward the spatial prior when match entropy is high. Trained on train wells with virtual-PS augmentation spanning the real PS-fraction range.

## 4. CV design

- **Group by typewell/pad** (shared typewells ⇒ same pad ⇒ neighbors), not just by well, to avoid leaking neighbors into validation.
- Validate at the **real PS**; train with **random virtual-PS** spanning 0.14–0.65.
- Report **pooled RMSE** over predicted feet + the **per-well RMSE distribution** (tail is what matters).
- Decide random/pad-grouped vs spatial-block CV after checking test-interleaving hypothesis.

## 5. Baselines & targets

| Baseline | Purpose |
|---|---|
| Persistence (last known TVT) | Floor; ~16 ft pooled on a 200-well sample. |
| Spatial prior only (kriging `F(X,Y)`) | Isolates GR contribution; catastrophe fallback. |
| Classical DP solver (no DL) | Competitive submittable target (~4.86 hypothesis). |
| + DL refiner | Push past the classical ceiling. |

## 6. Milestones

1. **Foundation + honest baselines.** CV harness, leakage guard, per-well GR calibration, persistence + spatial-prior baselines, verify test-interleaving & set CV scheme.
2. **Classical DP solver.** Cost volume + Viterbi + jump state + posterior mean + spatial-prior gating. Get a real, competitive, submittable number.
3. **DL refiner.** Cost-volume CNN + learned transitions + confidence-gated blend. Beat the classical ceiling.
4. **Tune & finalize.** Window/scale ensemble over unary variants, per-well OOF blend weights, runtime hardening for the rerun.

*M3's design is deliberately informed by M2's empirical failure modes — don't over-specify the refiner before the classical solver shows where it breaks.*

## 7. DL contribution (for the writeup)

Differentiable **cost-volume refinement + learned dynamic-programming decoding + calibrated uncertainty gating** for well-log correlation — a novel, defensible DL system, stronger than an off-the-shelf Transformer, and directly motivated by the verified structure of the problem.

## 8. Compute (PACE-ICE)

Data ~1.3 GB (fits in RAM). Single V100/A100 is ample within 8 hr / 16 GPU-hr limits. Interactive node for dev, batch (`sbatch`) for full runs. Env + packages + data in `~/scratch`. Torch matched to node CUDA.

## 9. Risks

- Mis-correlation tails with no fallback → mitigated by spatial prior + confidence gating (primary design driver).
- CV leakage via shared typewells/pads → group-aware CV.
- GR-consistency / cost-volume local minima → global DP decode instead of soft local losses.
- Augmentation/validation PS-fraction mismatch → span 0.14–0.65.
- Overfitting the spatial prior if test is extrapolative → validate interleaving; keep GR as primary signal.
