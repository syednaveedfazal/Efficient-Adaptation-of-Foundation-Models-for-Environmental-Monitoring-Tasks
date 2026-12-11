#!/bin/bash
# Reusable SLURM runner for zero-leakage two-stage CTS-56% (S=192, M=448) across seeds & label budgets.
# Usage: sbatch ... scripts/run_cts56_budget_job.sh <SEED> <BUDGET>
# Example: sbatch ... scripts/run_cts56_budget_job.sh 123 010pct
set -eo pipefail

SEED="${1:?Missing SEED (e.g. 42, 123, or 456)}"
BUDGET="${2:?Missing BUDGET (e.g. 001pct, 010pct, 025pct, 100pct)}"

cd /home/s07akhan/EAFM
PY=/home/s07akhan/.conda/envs/p29/bin/python
SPLIT="data/splits/seed_${SEED}/split_${BUDGET}.json"
WORK="/tmp/cts56_work_s${SEED}_${BUDGET}_${SLURM_JOB_ID}"
mkdir -p "$WORK/student" results/cts results/checkpoints/cts
trap 'rm -rf "$WORK"' EXIT

case "$BUDGET" in
  001pct) P_EPOCHS=100; P_BS=4 ;;
  010pct) P_EPOCHS=80;  P_BS=8 ;;
  025pct) P_EPOCHS=60;  P_BS=8 ;;
  100pct) P_EPOCHS=40;  P_BS=8 ;;
  *) echo "Unknown BUDGET: $BUDGET" >&2; exit 1 ;;
esac

POLICY_CKPT="results/checkpoints/cts/policy_efficientnet_lite0_seed_${SEED}_split_${BUDGET}.pt"
POLICY_JSON="results/cts/policy_eval_seed_${SEED}_${BUDGET}.json"

echo "=== [CTS-56% seed=${SEED} ${BUDGET}] Stage 1: Training matched CTSPolicyNet (epochs=${P_EPOCHS}, bs=${P_BS}) on $(hostname) ==="
$PY scripts/train_cts_policy.py \
  --split_json "$SPLIT" \
  --epochs "$P_EPOCHS" \
  --batch_size "$P_BS" \
  --lr 1e-4 \
  --weight_decay 1e-3 \
  --seed "$SEED" \
  --out_ckpt "$POLICY_CKPT" \
  --out_json "$POLICY_JSON"

$PY -c "
import yaml
cfg = yaml.safe_load(open('configs/cts/prithvi_fcn_cts_56.yaml'))
cfg['seed'] = int('$SEED')
cfg['model']['params']['policy_ckpt_path'] = '$POLICY_CKPT'
cfg['trainer']['checkpoint_dir'] = '$WORK/student/'
yaml.safe_dump(cfg, open('$WORK/cts56_cfg.yaml', 'w'), sort_keys=False)
"

echo "=== [CTS-56% seed=${SEED} ${BUDGET}] Stage 2: Training CTS-56% (S=192, M=448) ==="
$PY scripts/train.py --config "$WORK/cts56_cfg.yaml" --split_json "$SPLIT" --seed "$SEED"

echo "=== [CTS-56% seed=${SEED} ${BUDGET}] ALL STEPS COMPLETED ==="
