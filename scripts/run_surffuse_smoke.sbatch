#!/bin/bash
#SBATCH -J rogii_surffuse
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/surffuse_smoke_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python -u rogii_surffuse.py --n_wells 28 --jobs 24 --exclude_radius 500 \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/surffuse_smoke.json
echo "DONE $(date)"
