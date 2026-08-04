#!/bin/bash
# THE DECIDER: (a) decompose ctrl into single-PF vs 128-seed ensemble, and
# (b) score the LEARNED cost volume (S1) through the SAME exact decoder.
#
# (a) settles whether "the grid-HMM solves the incumbent's own model exactly"
#     is even true.  blend_pf_seeds averages 128 INDEPENDENT PF runs weighted by
#     exp(loglik_s/scale) -- an ensemble over MODES, not a posterior mean.
# (b) is the S1 falsifier: does a learned emission beat ctrl GOOD 6.0950?
#SBATCH -J xattn_decomp
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=180G
#SBATCH -t 02:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/xattn_decomp_%j.out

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
    --emits id,dl \
    --taus 1,2,8,40 \
    --dl_npz /home/hice1/kpatel3009/scratch/rogii/repro/xattn_dl_s1_logC.npz \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/xattn_decomp.json
echo "DONE $(date)"
