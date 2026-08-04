#!/bin/bash
# (2) ENSEMBLE OF EXACT POSTERIORS OVER DELIBERATELY VARIED MODELS.
#
# Question: can a PRINCIPLED hedge (average the exact posterior MEANS of models
# varied along the axes we MEASURED) beat the incumbent's ACCIDENTAL hedge
# (128 noisy PFs of one model)?  Targets: ctrl GOOD 6.0950, RAND 7.5181.
#
# 24 variants = models {M0 (rate reverts to 0), M1 (reverts to the surface
# gradient r_surf, err std 0.0064)} x emissions {id (gs 38.6, the incumbent),
# calG (gs 13.4 -- the fillna(0) bug FIXED), calGS51 (+51ft GR smoothing:
# oracle R^2 .396->.597), calGS51A (+heel-affine: oracle gain med 0.759)}
# x tau {1, 4, 16}.  Averaged with EQUAL weights and with LIKELIHOOD-TEMPERED
# weights (the exact analogue of blend_pf_seeds, same scales 3/5/8/12).
#
# Cost: 24 x 8.2 s/well = ~200 s/well vs 54.6 s/well for ctrl's 128 PFs.
# 28 tail-enriched smoke wells + 20 RANDOM wells scored SEPARATELY (a
# tail-enriched smoke read 9.94 and was 12.47 on the full 773 -- never again).
#SBATCH -J xattn_widen
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=180G
#SBATCH -t 04:00:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/xattn_widen_%j.out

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
    --emits id,calG \
    --taus 1 --widen 1,2,4,8,16,32 \
    --out_json /home/hice1/kpatel3009/scratch/rogii/repro/xattn_widen.json
echo "DONE $(date)"
