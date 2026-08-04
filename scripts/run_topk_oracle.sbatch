#!/bin/bash
#SBATCH -J rogii_topk
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/topk_oracle_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=~/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python rogii_topk_oracle.py --n_wells 0 --n_seeds 128 --n_particles 500 --jobs 24 \
    --dedupe_ft 3.0 \
    --save /home/hice1/kpatel3009/scratch/rogii/repro/topk_candidates.npz
echo "DONE $(date)"
