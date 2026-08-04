#!/bin/bash
#SBATCH -J dipgain
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p coc-cpu
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=96G
#SBATCH -t 00:40:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/repro/dipgain_%j.out
set -e
cd /home/hice1/kpatel3009/scratch/rogii/tvt-project/scripts
module load anaconda3/2023.03 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
export ROGII_DATA_ROOT=~/scratch/rogii/data
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
echo "START $(date)"
python -u rogii_dipprior.py --n_wells 0 --wells "03a935ae,060ab2b8,09053135,0dc5e64d,113011eb,11d0f5ac,14ab73fb,1619e2ca,1beca81d,201661b5,29de15c8,33c40295,3407f5bf,3584a6eb,37344c2a,3932faa6,3ef98781,4c2208f5,53134831,5aef5c6c,5f4d2a52,69e41fa6,6ae68655,727a3a10,8050c789,87695469,8b9d8326,8cc21f01,939d9c34,93f5d2e6,9c350a6a,9d4272e3,9dfff011,9efc812e,a4f989c2,a87433c9,ab112491,c03fba65,cb34231f,d84b621b,d90aa14c,dafc88c3,dd6bc5b2,e3b34f5b,e46f4ef4,e5ff9fd2,e748dd88,fba7683c,fd710aea"   --n_seeds 128 --n_particles 500 --jobs 24   --exclude_radius 500 --gain 1.0 --init_rate 1   --rate_override_json /home/hice1/kpatel3009/scratch/rogii/repro/gain_override.json   --out_json /home/hice1/kpatel3009/scratch/rogii/repro/dipgain_subset.json
echo "DONE $(date)"
