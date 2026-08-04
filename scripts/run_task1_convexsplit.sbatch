#!/bin/bash
# TASK 1: convex-oracle split-half generalization over the FROZEN
# multimodal_candidates.npz pool.  Read-only on the artifact.
# Distinct outputs: task1_convexsplit.json / task1cs_%j.out -- no collision with
# rogii_gridhmm / rogii_gradfuse* / rogii_dipselect / rogii_multimodal.
#SBATCH -J rogii_t1cs
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/task1cs_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=~/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=8
echo "START $(date)"
python -u rogii_task1_convexsplit.py \
    --n_wells 0 --iters 800 --block 200 --seed 0 \
    --out /home/hice1/kpatel3009/scratch/rogii/repro/task1_convexsplit.json
echo "DONE $(date)"
