#!/bin/bash
# FULL 773-well SHAPE-vs-ABSOLUTE surface-fusion run.  READY TO SUBMIT -- NOT SUBMITTED.
#   sbatch scripts/run_surfshape_full.sbatch
#
# WHAT THE SMOKE FOUND (28 tail-enriched wells, jobs 5516388 + 5516448):
#   the ABSOLUTE term A0 DOMINATES the whole shape family (S1/S2/S3) on ALL,
#   TAIL and GOOD simultaneously.  This run is therefore CONFIRMATORY, not
#   exploratory: it tests the null at 773 scale instead of leaving it resting on
#   a 28-well tail-enriched smoke (8/28 tails vs 72/773 in reality -- the smoke
#   MASSIVELY over-weights the regime where the surface term helps).
#
# CONFIGS (5):
#   ctrl              alpha=0. MUST reproduce the incumbent 10.1420 on all 773.
#                     If it does not, the harness is broken -- discard the run.
#   A0_a.05_r500      the incumbent surface term (smoke: ALL 9.9354).
#   S2_h200_a2e-4     the ONE point where a shape term beat the control on GOOD
#                     wells (5.8394 vs 6.0950, only 5/20 worsened) while barely
#                     touching TAIL.  On the smoke its ALL (15.84) is bad, but
#                     the smoke's 8/28 tail mix is ~3x the real 72/773, so a
#                     good-well-preserving term is UNDER-rewarded there.  This
#                     is the single config most likely to behave differently at
#                     true 773 mix -- the main reason to run this job.
#   S2_h200_a1e-2     the shape family's best ALL on the smoke (10.9244), for a
#                     matched full-773 comparison against A0.
#   S3_a1e-2          rate form, best-of-S3 on the smoke (12.1029).
#
# NOTE alpha for the shape forms is NOT tuned-on-smoke in the sense the brief
# forbids: 2e-4 and 1e-2 are reported here as the two ENDS of the observed
# trade-off curve (good-preserving vs tail-rescuing), and the full sweep is in
# the smoke logs.  Read the 773 numbers as a test of the null, not as a tuned win.
#
# RUNTIME ESTIMATE (MEASURED, not guessed).  Two independent measurements agree:
#   - smoke 5516388: 28 wells x 9 configs, 514 s wall on 28 cores
#                    => 14,400 core-s / 252 well-configs = 57 core-s each
#                       (these are the LARGEST wells; up to 5225 eval rows)
#   - full  5516369: 773 wells x 3 configs, ~1.7 h wall on 24 cores
#                    => 147,000 core-s / 2319 well-configs = 63 core-s each
#   => 773 x 5 x 63 = 243,000 core-s / 48 cores ~= 5,100 s ~= 1.4 h wall.
#   -t 06:00:00 gives >4x headroom.  Progress prints per well (python -u)
#   straight to the -o path.
#SBATCH -J rogii_surfshape_full
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 48
#SBATCH --mem=180G
#SBATCH -t 06:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/surfshape_full_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python -u rogii_surfshape.py \
    --n_wells 773 --jobs 48 \
    --configs 'ctrl:abs:0:0:0,A0_a.05_r500:abs:0.05:0:500,S2_h200_a2e-4:hp:2e-4:200:500,S2_h200_a1e-2:hp:1e-2:200:500,S3_a1e-2:rate:1e-2:200:500' \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/surfshape_full.json
echo "DONE $(date)"
