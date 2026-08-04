#!/bin/bash
#SBATCH -J rogii_repro
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/repro_full_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/repro
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=~/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python rogii_repro_cv.py --n_wells 0 --n_seeds 128 --jobs 24 --datum \
    --save /home/hice1/kpatel3009/scratch/rogii/repro/repro_full_preds.npz
echo "DONE $(date)"
