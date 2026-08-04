#!/bin/bash
# FULL 773: gradient-coupled (residual-space) PF vs the level-attraction fusion.
# READY TO SUBMIT -- NOT SUBMITTED BY THE AGENT.  `sbatch run_resfilt_full.sbatch`
#
# --n_wells 0 => ALL wells (no tail-enrichment), so the pooled numbers here ARE
# directly comparable to the 10.1420 incumbent and the 9.6459 of variant (a).
# ctrl must land on 10.1420 -- that is the gate on the whole run.
#
# Config set is TRIMMED to the questions the smoke left OPEN.  G1 alone (no
# level term) is REFUTED on the smoke (TAIL 26.76 vs ctrl 31.47 vs A0 11.54) and
# is kept only as ONE reference row, not as a candidate.  The open questions are:
#   1. does G3 (gradient coupling + level term) beat A0 (level term alone) on the
#      REAL 773 distribution, at MATCHED alpha?   -> A0_a.02 vs G3_h1000_a.02
#   2. is the MD-VARYING gradient better than a CONSTANT sustained dip, at
#      matched alpha?  (the smoke could NOT resolve this) -> G3_h1000 vs G3_hInf
#   3. is any G3 gain robust to exclusion radius? -> G3_h1000_a.02 at r=500/1000
# alpha=0.01 is included because it WON the smoke (8.2716) but that win is
# knife-edge (see report): it rides on well 5f4d2a52 snapping out of a wrong GR
# mode, and it does NOT survive r=1000.  It is here to be FALSIFIED on 773, not
# because it is believed.
#
# RUNTIME (measured, not guessed): the 9-config/28-well smoke used cput=03:50:04
# => ~55 s per well-config.  773 wells x 8 configs x 55 s = ~340k s cpu / 96
# cores = ~60 min, plus ~5 min load+surface.  -t 04:00:00 is a ~3.5x margin.
#SBATCH -J rogii_resfilt_full
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 96
#SBATCH --mem=360G
#SBATCH -t 04:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/resfilt_full_%j.out

set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python -u rogii_resfilt.py --n_wells 0 --jobs 96 \
    --configs 'ctrl:u:0:0:0:0,A0_a.02_r500:u:0:0:500:0.02,A0_a.05_r500:u:0:0:500:0.05,G1_h1000_r500:res:1:1000:500:0,G3_h1000_a.01_r500:res:1:1000:500:0.01,G3_h1000_a.02_r500:res:1:1000:500:0.02,G3_hInf_a.02_r500:res:1:1e9:500:0.02,G3_h1000_a.02_r1000:res:1:1000:1000:0.02' \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/resfilt_full.json
echo "DONE $(date)"
