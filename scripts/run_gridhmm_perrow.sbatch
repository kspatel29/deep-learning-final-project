#!/bin/bash
#SBATCH -J gridhmm_perrow
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 28
#SBATCH --mem=180G
#SBATCH -t 04:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/gridhmm_perrow_%j.out
set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
echo "START $(date)"
python -u rogii_gridhmm.py --n_wells 0 --jobs 28 --n_seeds 128 \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/gridhmm_full.json \
    --out_npz /home/hice1/kpatel3009/scratch/rogii/repro/gridhmm_full_perrow.npz
echo "DONE $(date)"
