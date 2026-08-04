#!/bin/bash
# STAGE A -- THE CONTROL: emission CALIBRATION sweep on the exact grid-HMM.
#
# Tests whether E4 ("the emission is mis-specified => we need representation
# learning") survives contact with the measured facts that the emission is
# merely MIS-CALIBRATED: gs inflated 3.68x by a fillna(0) bug, and a per-station
# product that overcounts correlated noise ~104x.
#
# 28 tail-enriched smoke wells (the SAME 28 used throughout) + 20 RANDOM wells
# scored separately (the tail-enriched smoke has fooled this project before).
#SBATCH -J rogii_xattn_cal
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=180G
#SBATCH -t 02:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/xattn_cal_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python -u rogii_xattn.py \
    --n_wells 28 --rand_wells 20 --jobs 24 --n_seeds 128 \
    --models M0,M1 \
    --emits id,calG,calGS51,calGS51A \
    --taus 1,2,4,8,16,32,64 \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/xattn_cal.json
echo "DONE $(date)"
