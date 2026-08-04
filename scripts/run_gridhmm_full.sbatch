#!/bin/bash
# FULL 773-well EXACT GRID-HMM run.  READY TO SUBMIT -- NOT SUBMITTED.
#   sbatch scripts/run_gridhmm_full.sbatch
#
# ============================ WHAT THE SMOKE FOUND ==========================
# 28 tail-enriched wells, job 5516609.  ctrl==saved incumbent to 1.5e-12 (gate OK).
#
#   config              ALL      TAIL      GOOD
#   ctrl            17.7728   31.4661    6.0950
#   M0_filt         15.7323   23.2730   11.2212
#   M0_smooth       17.3968   26.8412   11.3988     <- SMOOTHER WORSE THAN FILTER
#   M2_filt_proj    13.5407   19.7795    9.8699     <- best HMM ALL
#   M2_smooth_proj  17.6595   27.9372   10.8688
#
# 1) THE BACKWARD PASS DOES NOT HELP.  Smoother minus filter is POSITIVE (worse)
#    in 8/8 model x projection combinations on ALL: M0 +1.66, M1 +0.94, M2 +3.69,
#    M3 +1.30.  This is a NULL, and a clean one: same model, same emission, exact
#    inference, only the backward pass differs.
# 2) NOTHING IMPROVES THE BULK.  Every HMM config is WORSE than ctrl on GOOD
#    (best 9.87 vs 6.0950).  V3 says the bulk must reach ~5.11.  This is not it.
# 3) BUT: the EXACT FILTER of the INCUMBENT'S OWN MODEL (M0_filt) beats the PF's
#    approximation of that same model on ALL (15.73 vs 17.77) and TAIL (23.27 vs
#    31.47) while being much worse on GOOD (11.22 vs 6.10).  The PF's inference
#    error is ACCIDENTALLY REGULARISING: it fails to follow the GR likelihood, and
#    on good wells the likelihood is the thing leading you astray.
#
# THIS RUN IS THEREFORE CONFIRMATORY, NOT EXPLORATORY.  It tests the null at 773
# scale rather than leaving it on a 28-well tail-enriched smoke (8/28 tail vs
# 72/773 real => the smoke MASSIVELY over-weights the regime where the exact
# filter wins and under-weights the bulk where it loses).  EXPECTATION: at the
# real 5.4% tail mix the HMM's ALL will be WORSE than the incumbent, because the
# bulk dominates and the HMM loses the bulk.  Run it to nail the null, not to win.
#
# RUNTIME: smoke measured 26-58 s/well wall (ctrl PF 128 seeds ~ 40s dominates;
# all 4 HMM models together ~ 24s).  773 wells / 28 cores * ~60s ~= 28 min.
# Budget 4h for the long wells + memory contention.  Peak mem on the smoke was
# 38.8 GB with 28 workers; 180G is ample headroom.
#
#SBATCH -J rogii_gridhmm_full
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 28
#SBATCH --mem=180G
#SBATCH -t 04:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/gridhmm_full_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
# --n_wells 0 => ALL 773 train wells (the tail-enriched smoke ordering is dropped)
python -u rogii_gridhmm.py --n_wells 0 --jobs 28 --n_seeds 128 --mode \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/gridhmm_full.json
echo "DONE $(date)"
