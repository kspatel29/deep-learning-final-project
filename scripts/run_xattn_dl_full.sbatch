#!/bin/bash
# ============================================================================
# READY TO SUBMIT -- BUT I RECOMMEND *NOT* SUBMITTING IT.  Read this first.
# ============================================================================
# This is the production training run for the learned cost volume, as briefed:
# 5-fold well-level CV, wider model, long schedule.  It is complete and correct
# and it will run.  I am handing it over because it was asked for, NOT because
# the evidence supports it.  The evidence (all on the same 28 smoke + 20 random
# wells, both gates passing) says:
#
#  1. The S1 formulation in the brief is an INVALID falsifier.  Block-level CE
#     and decoded RMSE are DISSOCIATED, measured:
#        hand emission  : CE 8.79 (WORSE than uniform 7.46) -> decodes GOOD 10.21
#        learned volume : CE 5.99 (BEST of anything tried)  -> decodes GOOD 30.73
#     Training C to concentrate on the true TVT makes it 9.9x FLATTER per station
#     (0.074 vs 0.733 nats/station).  The decoder chains ~4840 of those, so the
#     learned emission carries ~10x less chained contrast and the decode collapses
#     to dead reckoning (~30 ft of drift over a 4840 ft suffix -- which is exactly
#     the RMSE observed).  Optimising S1 harder optimises the wrong thing.
#
#  2. The premise that motivated the whole build is refuted.  "The grid-HMM solves
#     the incumbent's OWN model exactly" is FALSE: `rogii_repro.blend_pf_seeds`
#     makes the incumbent a LIKELIHOOD-WEIGHTED AVERAGE OVER 128 INDEPENDENT PF
#     RUNS.  Like-for-like (job 5516702):
#        pf_seed0 (ONE PF)      GOOD 13.08
#        pf_seed1 (ONE PF)      GOOD 11.54
#        exact grid-HMM         GOOD 11.22   <- EXACT BEATS APPROXIMATE, as it must
#        pf_mean (128 seeds)    GOOD  8.70
#        pf_s8   (tempered)     GOOD  7.01
#        ctrl (+beam+selector)  GOOD  6.09
#     The entire 11.22-vs-6.09 gap E4 attributed to the EMISSION is the ENSEMBLE.
#     There is no anomaly for representation learning to explain.
#
# WHAT I WOULD RUN INSTEAD (in priority order):
#  A. Ensemble/hedging on the exact decoder.  Seeds differ by 3.67 ft per station
#     => each PF is a different MODE and averaging them is worth ~5 RMSE on GOOD.
#     The exact HMM has the FULL posterior; the question is why its mean loses to
#     a 128-member mode average.  Answer that before adding parameters.
#  B. Model the CORRELATED GR residual explicitly (a third, slowly-varying bias
#     state).  Measured: residual tau_eff ~104-157, so per-station calibration is
#     UNACHIEVABLE -- you must either overcount (sharp+biased, = the incumbent) or
#     undercount (flat, drifts, = the learned volume).  Neither is right; an
#     explicit bias state is the only way to be honest AND informative.
#  C. If DL stays in scope, train END-TO-END through the decoder against pooled
#     MSE (the brief's S2).  It is the only formulation whose objective is the
#     metric.  S1 cannot be fixed by more epochs.
# ============================================================================
#SBATCH -J xattn_dl_full
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/xattn_dl_full_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
echo "START $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# RUNTIME: measured 13 s/epoch on one V100 at 725 wells x 24 blocks/well
# (86,978 params -- the model is tiny; the data pipeline dominates).
# 120 epochs ~ 26 min/seed.  4 seeds ~ 1.8 h.  GPU memory < 4 GB.
for SEED in 0 1 2 3; do
  echo "=== SEED $SEED ==="
  python -u rogii_xattn_dl.py --epochs 120 --seed $SEED --d 64 \
      --blocks_per_well 32 --wells_per_step 4 --lr 3e-4 \
      --out /home/hice1/kpatel3009/scratch/rogii/repro/xattn_dl_full_s${SEED}
  python -u rogii_xattn_dl.py \
      --export_only /home/hice1/kpatel3009/scratch/rogii/repro/xattn_dl_full_s${SEED}_ck.pt \
      --out /home/hice1/kpatel3009/scratch/rogii/repro/xattn_dl_full_s${SEED}
done

# ABLATION the brief asked for: the TVT-prior logit adjustment.
python -u rogii_xattn_dl.py --epochs 120 --seed 0 --d 64 --logit_adjust \
    --out /home/hice1/kpatel3009/scratch/rogii/repro/xattn_dl_full_la
echo "DONE $(date)"

# Then score through the SAME exact decoder + the SAME gates:
#   sbatch run_xattn_decomp.sbatch   (edit --dl_npz to the export above)
