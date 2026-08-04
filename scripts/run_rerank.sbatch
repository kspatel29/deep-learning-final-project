#!/bin/bash
#SBATCH -J rogii_rerank
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/rerank_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=~/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python -u rogii_rerank.py \
    --npz /home/hice1/kpatel3009/scratch/rogii/repro/topk_candidates.npz \
    --jobs 24 --marker ASTNU --cell_ft 150 --knn 48 --win_ft 10 \
    --out /home/hice1/kpatel3009/scratch/rogii/repro/rerank_report.json
echo "DONE $(date)"
