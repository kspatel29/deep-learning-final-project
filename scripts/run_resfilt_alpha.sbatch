#!/bin/bash
# SMOKE: gradient-coupled (residual-space) PF vs level-attraction fusion.
# 28 tail-enriched wells, 16 configs, n_seeds=128 so that (a) ctrl is bit-exact
# vs the saved incumbent pool and (b) A0_a.05_r500 reproduces the published
# 9.9354 / 11.5377 / 9.1918 on these same wells (HARNESS CHECK).
#SBATCH -J rogii_resfilt_alpha
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 28
#SBATCH --mem=96G
#SBATCH -t 01:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/resfilt_alpha_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python -u rogii_resfilt.py --n_wells 28 --jobs 28 \
    --configs 'ctrl:u:0:0:0:0,A0_a.005_r500:u:0:0:500:0.005,A0_a.01_r500:u:0:0:500:0.01,A0_a.02_r500:u:0:0:500:0.02,G3_h1000_a.005_r500:res:1:1000:500:0.005,G3_h1000_a.01_r500:res:1:1000:500:0.01,G3_h1000_a.02_r500:res:1:1000:500:0.02,G3_hInf_a.01_r500:res:1:1e9:500:0.01,G3_h1000_a.01_r1000:res:1:1000:1000:0.01' --out_json /home/hice1/kpatel3009/scratch/rogii/repro/resfilt_alpha.json
echo "DONE $(date)"
