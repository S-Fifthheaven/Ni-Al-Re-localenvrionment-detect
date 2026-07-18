#!/bin/bash
#SBATCH --job-name=Ni3Al_HMC_MS
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --time=240:00:00
#SBATCH --output=hmc_ms.%j.out

source ~/miniconda3/etc/profile.d/conda.sh
conda activate lmp_plmd_py

cd $SLURM_SUBMIT_DIR

srun -n $SLURM_NTASKS python run_hmc_ms.py \
  --input ../mc_continue.5000000.restart \
  --reference ../Ni3Al_202020.lmp \
  --potential ../Mishin-Ni-Al-2009.eam.alloy \
  --temperature 1400 \
  --max-trials 10000 \
  --target-trials 5000000 \
  --batch-size 10000 \
  --log-every 100 \
  --output-dir hmc_ms_run

conda deactivate
