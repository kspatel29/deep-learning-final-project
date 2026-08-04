#!/bin/bash
# SMOKE: exact grid-HMM fixed-interval smoother vs the incumbent PF.
# 28 tail-enriched wells (the SAME 28 used throughout), 4 model variants,
# each reported FILTERED and SMOOTHED x {raw, +projection}.
#SBATCH -J rogii_gridhmm_smoke
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 28
#SBATCH --mem=180G
#SBATCH -t 01:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/gridhmm_smoke_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python -u rogii_gridhmm.py --n_wells 28 --jobs 28 --n_seeds 128 --mode \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/gridhmm_smoke.json
echo "DONE $(date)"
