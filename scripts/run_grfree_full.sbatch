#!/bin/bash
#SBATCH -J rogii_grfree
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 28
#SBATCH --mem=120G
#SBATCH -t 01:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/grfree_full_%j.out
set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python -u rogii_grfree.py --n_wells 0 --jobs 28 --exclude_radius 1000 \
    --out_npz /home/hice1/kpatel3009/scratch/rogii/repro/grfree_full_perrow.npz
echo "DONE $(date)"
