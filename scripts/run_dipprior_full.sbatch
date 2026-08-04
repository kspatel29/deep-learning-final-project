#!/bin/bash
# FULL 773-well dip-prior run. Compares, on identical wells/eval masking:
#   BASELINE (rate_mean=0)   -> MUST reproduce B_sel_proj pooled 10.1420
#   DIP PRIOR (rate_mean=r_hat from the neighbour-marker-surface gradient)
# Runtime estimate from the 24-well smoke: 2 PF ensembles ~= 140 s/well
# single-core => 773 * 140 / 24 cores ~= 75 min. -t 3:00:00 leaves headroom.
#SBATCH -J dip_full
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/dip_full_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=~/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"

python -u rogii_dipprior.py --n_wells 0 \
  --n_seeds 128 --n_particles 500 --jobs 24 \
  --exclude_radius "${EXCL:-0}" --gain "${GAIN:-1.0}" --init_rate 1 \
  --out_json /home/hice1/kpatel3009/scratch/rogii/repro/dip_full_excl${EXCL:-0}.json

echo "DONE $(date)"
