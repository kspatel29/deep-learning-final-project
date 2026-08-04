#!/bin/bash
# FULL 773-well surface-fused PF sweep.  READY TO SUBMIT -- NOT SUBMITTED.
#   sbatch scripts/run_surffuse_full.sbatch
# Runtime estimate: smoke measured ~64 s/well/alpha single-core.
#   773 wells x 3 alphas x 64 s = 148,000 core-s / 24 cores ~= 1.7 h wall.
#   -t 04:00:00 gives ~2.3x headroom. Progress is per-well to the -o path.
#SBATCH -J rogii_surffuse_full
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/surffuse_full_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
# alpha=0 is the incumbent control and MUST reproduce 10.1420 on all 773.
python -u rogii_surffuse.py \
    --n_wells 773 --jobs 24 --exclude_radius 500 --surf_sigma 20 \
    --alphas 0,0.05,0.1 \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/surffuse_full.json
echo "DONE $(date)"
