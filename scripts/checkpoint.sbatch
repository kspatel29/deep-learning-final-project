#!/bin/bash
#SBATCH -N 1
#SBATCH -c 8
#SBATCH -t 01:15:00
#SBATCH --mem 16G
#SBATCH -J tvt_ckpt
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/checkpoint_%j.out

set -e
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
cd ~/scratch/rogii/tvt-project
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export OMP_NUM_THREADS=8
echo "host=$(hostname) start=$(date)"
python scripts/run_solver_checkpoint.py --n-random 30 --seed 0
echo "end=$(date)"
