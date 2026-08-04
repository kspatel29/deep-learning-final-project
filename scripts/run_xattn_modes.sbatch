#!/bin/bash
# MODE-LEVEL TEMPERING -- the deliberate version of the incumbent's accident.
#
# The mechanism: 500-particle filters cannot represent an ~8x-overconfident,
# tau_eff~104-157-correlated posterior, so each seed MODE-COLLAPSES at random.
# blend_pf_seeds is therefore sum_k w_k*path_k with w_k ~ exp(ll_k/scale) -- a
# TEMPERED MODE MIXTURE, and `scale` is a MODE-LEVEL TEMPERATURE doing the
# load-bearing statistical work.
#
# Object = distinct global TRAJECTORIES (not per-station marginal peaks; and not
# exact posterior samples -- averaging those converges to the posterior MEAN,
# the ~10 wall). The 128 seed paths ARE the modes, already computed => free.
#   thresh: cluster seeds by mean predicted TVT (0 = no clustering = the GATE)
#   scales: swept FAR beyond the PF's accidental {3,5,8,12}, both directions
#           (0.5 -> nearly untempered/argmax; 512 -> unweighted mode average)
#   cnt vs eq: with/without the "how many seeds got lucky" count
# GATE 3: thresh=0 + cnt must reproduce pf_s{scale} bit-exactly.
#SBATCH -J xattn_modes
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=180G
#SBATCH -t 04:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/xattn_modes_%j.out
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
    --models '' --emits id --taus 1 \
    --mode_thresh 0,1,3,6,12 \
    --mode_scales 0.5,1,2,3,5,8,12,24,64,512 \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/xattn_modes.json
echo "DONE $(date)"
