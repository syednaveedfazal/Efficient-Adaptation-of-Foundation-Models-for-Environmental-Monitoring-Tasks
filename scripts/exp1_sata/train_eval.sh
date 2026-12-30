#!/bin/bash
#SBATCH --job-name=e1_train
#SBATCH --partition=A40short
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --output=results/exp1_sata/logs/slurm/%x_%j.out
#SBATCH --error=results/exp1_sata/logs/slurm/%x_%j.err
# Train one run, then write its KPI row (val-selected checkpoint, val and test scores).
# Submitted by scripts/exp1_sata/submit.sh with CONFIG, SPLIT and MODEL in the environment.
set -u
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME at $(date) | $CONFIG | $SPLIT | $MODEL"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate p29
export TMPDIR="$HOME/p29_tmp/${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
nvidia-smi --query-gpu=name,uuid --format=csv,noheader
# node-02 has a GPU with uncorrectable ECC errors: check that CUDA works before training.
if ! python -c "import torch; x = torch.randn(256, 256, device='cuda'); (x @ x).sum().item()"; then
  echo "GPU check failed on $SLURMD_NODENAME"; exit 3
fi
python -u scripts/train.py --config "$CONFIG" --split_json "$SPLIT" || exit 1
TAG=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['run_tag'])" "$CONFIG")
RUN="${TAG}_$(basename "$(dirname "$SPLIT")")_$(basename "$SPLIT" .json)"
CKPT=$(ls -t results/exp1_sata/checkpoints/"$RUN"/epoch=*/*.ckpt | head -1)
[ -z "$CKPT" ] && { echo "no checkpoint for $RUN"; exit 1; }
python -u scripts/eval_kpis.py --config "$CONFIG" --ckpt "$CKPT" --split_json "$SPLIT" --model "$MODEL" || exit 1
echo "Done at $(date)"
