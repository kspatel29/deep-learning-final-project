#!/bin/bash
#SBATCH -J rogii_dipselect
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/dipselect_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python -u rogii_dipselect.py \
    --npz /home/hice1/kpatel3009/scratch/rogii/repro/multimodal_candidates.npz \
    --dipjson /home/hice1/kpatel3009/scratch/rogii/repro/dip_full_excl500.json \
    --jobs 24 --marker ASTNU \
    --out /home/hice1/kpatel3009/scratch/rogii/repro/dipselect_report.json \
    --dump /home/hice1/kpatel3009/scratch/rogii/repro/dipselect_diag.npz
echo "DONE $(date)"
