#!/bin/bash
# Unified SLURM runner for Exp 2 CTS-56% across both datasets (sa_crop 5-class & burn_scar val_dev/val_test).
# All checkpoints are written to /tmp and automatically deleted immediately after eval_kpis.py saves results.
#
# Usage: sbatch ... scripts/run_exp2_cts_job.sh <DATASET: sa_crop|burn_scar> <SEED> <BUDGET>
set -eo pipefail

DATASET="${1:?Missing DATASET (sa_crop or burn_scar)}"
SEED="${2:?Missing SEED (42, 123, or 456)}"
BUDGET="${3:?Missing BUDGET (001pct, 010pct, 025pct, or 100pct)}"

cd /home/s07akhan/EAFM
PY=/home/s07akhan/.conda/envs/p29/bin/python
WORK="/tmp/exp2_cts_${DATASET}_s${SEED}_${BUDGET}_${SLURM_JOB_ID}"
mkdir -p "$WORK/student" results/exp2_cts/logs results/exp2_cts/metrics results/exp2_cts/evals
trap 'rm -rf "$WORK"' EXIT

case "$BUDGET" in
  001pct) P_EPOCHS=100; P_BS=4 ;;
  010pct) P_EPOCHS=80;  P_BS=8 ;;
  025pct) P_EPOCHS=60;  P_BS=8 ;;
  100pct) P_EPOCHS=40;  P_BS=8 ;;
  *) echo "Unknown BUDGET: $BUDGET" >&2; exit 1 ;;
esac

POLICY_CKPT="$WORK/policy_s${SEED}_${BUDGET}.pt"

if [ "$DATASET" = "sa_crop" ]; then
  SPLIT="data/splits/sa_crop/seed_${SEED}/split_${BUDGET}.json"
  BASE_CFG="configs/cts/sa_crop/prithvi_fcn_cts_56_sa5.yaml"
  POLICY_JSON="results/exp2_cts/policy_eval_sa5_seed_${SEED}_${BUDGET}.json"
  RUN_TAG="sa_crop5_prithvi_fcn_cts_56"
  echo "=== [Exp2 CTS-56% sa_crop seed=${SEED} ${BUDGET}] Stage 1: PolicyNet on $(hostname) ==="
  $PY scripts/train_cts_policy.py \
    --dataset sa_crop \
    --class_remap 0,3,4,0,0,0,2,1,0,0 \
    --split_json "$SPLIT" \
    --val_json data/splits/sa_crop/val_scenes.json \
    --epochs "$P_EPOCHS" \
    --batch_size "$P_BS" \
    --lr 1e-4 \
    --weight_decay 1e-3 \
    --seed "$SEED" \
    --out_ckpt "$POLICY_CKPT" \
    --out_json "$POLICY_JSON"
elif [ "$DATASET" = "burn_scar" ]; then
  SPLIT="data/splits/seed_${SEED}/split_${BUDGET}.json"
  BASE_CFG="configs/cts/burn_cts_56_exp2.yaml"
  POLICY_JSON="results/exp2_cts/policy_eval_burn_seed_${SEED}_${BUDGET}.json"
  RUN_TAG="e2_burn_cts_56"
  echo "=== [Exp2 CTS-56% burn_scar seed=${SEED} ${BUDGET}] Stage 1: PolicyNet (val_dev) on $(hostname) ==="
  $PY scripts/train_cts_policy.py \
    --dataset burn_scar \
    --split_json "$SPLIT" \
    --val_json data/splits/val_dev.json \
    --epochs "$P_EPOCHS" \
    --batch_size "$P_BS" \
    --lr 1e-4 \
    --weight_decay 1e-3 \
    --seed "$SEED" \
    --out_ckpt "$POLICY_CKPT" \
    --out_json "$POLICY_JSON"
else
  echo "Unknown DATASET: $DATASET" >&2
  exit 1
fi

$PY -c "
import yaml
cfg = yaml.safe_load(open('$BASE_CFG'))
cfg['seed'] = int('$SEED')
cfg['model']['params']['policy_ckpt_path'] = '$POLICY_CKPT'
cfg['trainer']['checkpoint_dir'] = '$WORK/student/'
cfg['trainer']['log_dir'] = 'results/exp2_cts/logs'
cfg['trainer']['metrics_dir'] = 'results/exp2_cts/metrics'
yaml.safe_dump(cfg, open('$WORK/run_cfg.yaml', 'w'), sort_keys=False)
"

echo "=== [Exp2 CTS-56% ${DATASET} seed=${SEED} ${BUDGET}] Stage 2: Segmentation Training ==="
$PY scripts/train.py --config "$WORK/run_cfg.yaml" --split_json "$SPLIT" --seed "$SEED"

CKPT=$(find "$WORK/student/${RUN_TAG}_seed_${SEED}_split_${BUDGET}" -name "*.ckpt" | sort | tail -n 1)
echo "=== [Exp2 CTS-56% ${DATASET} seed=${SEED} ${BUDGET}] Stage 3: eval_kpis on $CKPT ==="
export KPI_OUT_DIR=results/exp2_cts
$PY scripts/eval_kpis.py \
  --config "$WORK/run_cfg.yaml" \
  --ckpt "$CKPT" \
  --split_json "$SPLIT" \
  --model "24L + CTS-56%" \
  --csv results/exp2_cts/kpis.csv

echo "=== [Exp2 CTS-56% ${DATASET} seed=${SEED} ${BUDGET}] DONE (checkpoints cleaned via /tmp trap) ==="
