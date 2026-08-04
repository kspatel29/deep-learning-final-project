#!/bin/bash
# FULL 773-well multi-modal proposal + oracle diagnostic.
# Writes to multimodal_candidates.npz (distinct from topk_candidates.npz, which
# job 5515736 / rogii_rerank.py consumes -- no collision).
#SBATCH -J rogii_mm
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/mm_full_%j.out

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
    --n_wells 0 \
    --n_seeds 128 --n_particles 500 \
    --n_dip 33 --dip_span 0.12 --n_off 4 --seeds_per_hyp 8 \
    --dedupe_ft 3.0 --jobs 24 \
    --save /home/hice1/kpatel3009/scratch/rogii/repro/multimodal_candidates.npz
echo "DONE $(date)"
