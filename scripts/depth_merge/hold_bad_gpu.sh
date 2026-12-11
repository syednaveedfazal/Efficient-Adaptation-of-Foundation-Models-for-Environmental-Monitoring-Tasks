#!/bin/bash
#SBATCH --job-name=dm_hold_ecc
#SBATCH --partition=A40short
#SBATCH --nodelist=node-02
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=08:00:00
#SBATCH --output=logs/dm_hold_%j.out
# Placeholder that occupies node-02's faulty GPU (uncorrectable ECC) so real jobs are not
# scheduled onto it. Exits immediately if the allocated GPU turns out to be healthy.
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate p29
nvidia-smi --query-gpu=index,uuid,ecc.errors.uncorrected.volatile.total --format=csv
if python -c "import torch; x=torch.randn(64,64,device='cuda'); (x@x).sum().item()" 2>/dev/null; then
  echo "allocated GPU is healthy - releasing after 90 s"; sleep 90; exit 0
fi
echo "holding faulty GPU until $(date -d '+8 hours')"; sleep 28500
