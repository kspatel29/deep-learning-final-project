#!/bin/bash
#SBATCH -J ens_gh
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/ens_gh_%j.out
set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=8
echo "START $(date)"
python -u rogii_ensemble.py --gridhmm /home/hice1/kpatel3009/scratch/rogii/repro/gridhmm_full_perrow.npz
echo "DONE $(date)"
