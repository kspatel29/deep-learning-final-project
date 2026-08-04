#!/bin/bash
# STAGE B / S1 -- THE FALSIFIER RUN.
# Train the learned cost volume on all 725 non-eval wells (the 28-well smoke and
# the 20 random eval wells are EXCLUDED by id), freeze it, export logC, and hand
# it to the exact grid-HMM for scoring by scripts/rogii_xattn.py.
#
# Sized to answer S1, not to win: ~8 epochs, ~25 min on one V100.
#SBATCH -J xattn_dl_s2
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/xattn_dl_s2_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
echo "START $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u rogii_xattn_dl.py --epochs 20 \
    --out /home/hice1/kpatel3009/scratch/rogii/repro/xattn_dl_s2
echo "--- EXPORT ---"
python -u rogii_xattn_dl.py \
    --export_only /home/hice1/kpatel3009/scratch/rogii/repro/xattn_dl_s2_ck.pt \
    --out /home/hice1/kpatel3009/scratch/rogii/repro/xattn_dl_s2
echo "DONE $(date)"
