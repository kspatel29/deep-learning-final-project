#!/bin/bash
#SBATCH -J rogii_mm_smoke
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 20
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/mm_smoke_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=~/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python -u rogii_multimodal.py \
    --n_wells 20 \
    --wells 5f4d2a52,81bf5923,4caa7289,ab112491,bb682ebd,11d0f5ac,8612b37f,d924e971 \
    --n_seeds 128 --n_particles 500 \
    --n_dip 25 --dip_span 0.08 --n_off 4 --seeds_per_hyp 4 \
    --dedupe_ft 3.0 --jobs 20 \
    --save /home/hice1/kpatel3009/scratch/rogii/repro/multimodal_smoke.npz
echo "DONE $(date)"
