#!/bin/bash
# SMOKE: shape-based surface fusion (S1/S2/S3) vs the absolute one (A0).
# 28 tail-enriched wells, 9 configs, n_seeds=128 (so alpha=0 is bit-exact vs the
# saved 10.1420 incumbent pool and the numbers are directly comparable to the
# published A0 table on these same wells).
#SBATCH -J rogii_surfshape_smoke
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 28
#SBATCH --mem=96G
#SBATCH -t 01:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/surfshape_smoke2_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python -u rogii_surfshape.py --n_wells 28 --jobs 28 \
    --configs 'ctrl:abs:0:0:0,A0_a.05_r500:abs:0.05:0:500,S2_h200_a2e-4:hp:2e-4:200:500,S2_h200_a1e-3:hp:1e-3:200:500,S2_h200_a1e-2:hp:1e-2:200:500,S2_h200_a1e-1:hp:0.1:200:500,S1_h200_a2e-4:diff:2e-4:200:500,S3_a1e-4:rate:1e-4:200:500,S3_a1e-2:rate:1e-2:200:500' \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/surfshape_smoke2.json
echo "DONE $(date)"
