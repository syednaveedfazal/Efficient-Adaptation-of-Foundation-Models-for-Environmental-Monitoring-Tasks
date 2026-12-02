#!/bin/bash
#SBATCH --job-name=dm_train
#SBATCH --partition=A40short
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/dm_%j.out
#SBATCH --error=logs/dm_%j.err
# Train one depth/merge run, then score its best (dev-selected) checkpoint with eval_full.py.
#   sbatch --export=ALL,CONFIG=configs/depth_merge/firstk8.yaml,SPLIT=data/splits/seed_42/split_010pct.json,\
#          MODEL="First-8 no KD",K=8,SCHED=none scripts/depth_merge/train_eval.sh
set -u
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME at $(date) | $CONFIG | $SPLIT | $MODEL k=$K sched=$SCHED"
CONDA_PATH=$(conda info --base)
source "$CONDA_PATH/etc/profile.d/conda.sh"
conda activate p29
export TMPDIR="$HOME/p29_tmp/${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
nvidia-smi --query-gpu=name,uuid --format=csv,noheader
# Pre-flight: node-02 has a GPU with uncorrectable ECC errors. If CUDA fails here, resubmit
# this run (same env, up to 3 retries) and exit instead of failing mid-training.
if ! python -c "import torch; x = torch.randn(256, 256, device='cuda'); (x @ x).sum().item()" 2>/dev/null; then
  RETRY=${RETRY:-0}
  echo "GPU pre-flight failed on $SLURMD_NODENAME (retry $RETRY)"
  if [ "$RETRY" -lt 3 ]; then
    sbatch --partition="$SLURM_JOB_PARTITION" --time=04:00:00 --job-name="$SLURM_JOB_NAME" \
      --export=ALL,CONFIG="$CONFIG",SPLIT="$SPLIT",MODEL="$MODEL",K="$K",SCHED="$SCHED",RETRY=$((RETRY + 1)) \
      scripts/depth_merge/train_eval.sh | tee -a results/depth_merge/jobs_retries.txt
  fi
  exit 3
fi

python -u scripts/train.py --config "$CONFIG" --split_json "$SPLIT" || exit 1
TAG=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['run_tag'])" "$CONFIG")
RUN="${TAG}_$(basename "$(dirname "$SPLIT")")_$(basename "$SPLIT" .json)"
CKPT=$(ls -t results/checkpoints/depth_merge/"$RUN"/epoch=*/*.ckpt | head -1)
[ -z "$CKPT" ] && { echo "no checkpoint for $RUN"; exit 1; }
python -u scripts/eval_full.py --ckpt "$CKPT" --split_json "$SPLIT" --run_name "$RUN" \
    --model "$MODEL" --k "$K" --schedule "$SCHED" --reused n
echo "Done at $(date)"
