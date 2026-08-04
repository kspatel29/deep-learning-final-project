#!/bin/bash
# (1) THE LIVE LEAD, ON THE FULL 773 -- does the incumbent's top-end stack
#     (beam + well-code selector + 30% ridge residual branch) HURT the bulk?
#
# On the 20 random wells: pf_s3 = 6.6391 vs ctrl = 7.5181, i.e. the PLAIN
# 128-seed tempered blend beat the full stack on typical wells.  n=20 is far too
# thin to act on (I flagged it SUSPECT OVERFIT myself: pf_s8 won GOOD, pf_s3 won
# RAND).  So settle it on ALL 773 wells, pooled -- directly comparable to the
# incumbent's 10.1420 -- plus the bulk/tail decomposition.
#
# No HMM models here (--models ''), so this is ONLY:
#   pf_seed0/1  a SINGLE particle filter
#   pf_mean     unweighted 128-seed mean
#   pf_s3/5/8/12  likelihood-tempered 128-seed blends  (w_s ~ exp(loglik_s/scale))
#   ctrl        the full incumbent = blend + beam + selector + ridge branch
# every row carrying the SAME projection, and GATE 1 (ctrl == the saved
# incumbent pool, bit-exact) still active.
#SBATCH -J xattn_pf773
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=180G
#SBATCH -t 04:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/xattn_pf773_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python -u rogii_xattn.py \
    --n_wells 0 --rand_wells 0 --jobs 24 --n_seeds 128 \
    --models '' --emits id --taus 1 \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/xattn_pf773.json
echo "DONE $(date)"
