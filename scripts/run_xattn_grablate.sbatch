#!/bin/bash
# GR ABLATION: how much is the GR channel worth INSIDE the decoder at all?
#
# Motivation (all measured): the hand emission's block CE is 8.79 vs uniform
# 7.46 -- the incumbent's per-station GR likelihood is WORSE THAN KNOWING
# NOTHING; score_gr-weighted means are the worst estimator in-band; there is no
# GR wiggle signature at window scale; and the dip prior ALONE scores 9.6459 on
# the full 773 vs the incumbent's 10.1420.
#
# emit=off  -> the emission is UNIFORM: pure dip prior + dynamics propagated
#              from the PS (where TVT is OBSERVED => exact initial condition).
#              This is dead reckoning with NO GR.
# vs emit=id / calG  -> the same decoder WITH GR.
# x M0 (rate reverts to 0) M1 (reverts to surface gradient) M2 M3, so the
# ablation is measured against EVERY dip prior, not just one.
# --clip adds the PF's TVT clip (typewell range +-100), a hard prior the
# grid-HMM otherwise lacks.
#SBATCH -J xattn_grabl
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=180G
#SBATCH -t 04:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/xattn_grabl_%j.out
set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
echo "=== A: GR ablated vs GR on, every dip prior, NO clip ==="
python -u rogii_xattn.py --n_wells 28 --rand_wells 20 --jobs 24 --n_seeds 128 \
    --models M0,M1,M2,M3 --emits off,id,calG --taus 1 \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/xattn_grabl_A.json
echo "=== B: same, WITH the PF's TVT clip ==="
python -u rogii_xattn.py --n_wells 28 --rand_wells 20 --jobs 24 --n_seeds 128 \
    --models M0,M1,M2,M3 --emits off,id,calG --taus 1 --clip \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/xattn_grabl_B.json
echo "DONE $(date)"
