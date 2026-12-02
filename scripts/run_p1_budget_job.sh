#!/bin/bash
# Reusable SLURM runner for matched-teacher P1-Conservative {12,16} + KD across seeds & label budgets.
# Usage: sbatch ... scripts/run_p1_budget_job.sh <SEED> <BUDGET>
# Example: sbatch ... scripts/run_p1_budget_job.sh 123 010pct
set -eo pipefail

SEED="${1:?Missing SEED (e.g. 123 or 456)}"
BUDGET="${2:?Missing BUDGET (e.g. 001pct, 010pct, 025pct, 100pct)}"

cd /home/s07akhan/EAFM
PY=/home/s07akhan/.conda/envs/p29/bin/python
SPLIT="data/splits/seed_${SEED}/split_${BUDGET}.json"
WORK="/tmp/p1_work_s${SEED}_${BUDGET}_${SLURM_JOB_ID}"
mkdir -p "$WORK/teacher" "$WORK/student" results/sata_topolora
trap 'rm -rf "$WORK"' EXIT

echo "=== [seed=${SEED} ${BUDGET}] Step A: Training matched Prithvi LoRA r=8 teacher on $(hostname) ==="
$PY scripts/train_lora_teacher.py \
  --config configs/prithvi_fcn_lora_r8.yaml \
  --split_json "$SPLIT" \
  --out_dir "$WORK/teacher" \
  --seed "$SEED"

TEACHER_CKPT=$($PY -c "import json; print(json.load(open('$WORK/teacher/teacher_meta.json'))['best_ckpt'])")
echo "=== [seed=${SEED} ${BUDGET}] Matched teacher ckpt: $TEACHER_CKPT ==="

$PY -c "
import yaml
cfg = yaml.safe_load(open('configs/sata_topolora/sata_exp1b_ee_b12_16.yaml'))
cfg['seed'] = int('$SEED')
cfg['teacher_ckpt'] = '$TEACHER_CKPT'
cfg['trainer']['checkpoint_dir'] = '$WORK/student/'
yaml.safe_dump(cfg, open('$WORK/p1_cfg.yaml', 'w'), sort_keys=False)
"

echo "=== [seed=${SEED} ${BUDGET}] Step B: Training P1-Conservative {12,16} + KD ==="
$PY scripts/train.py --config "$WORK/p1_cfg.yaml" --split_json "$SPLIT" --seed "$SEED"

P1_CKPT=$(find "$WORK/student/prithvi_fcn_sata_exp1b_ee_b12_16_seed_${SEED}_split_${BUDGET}" -name "*.ckpt" | sort | tail -n 1)
echo "=== [seed=${SEED} ${BUDGET}] Step C: Folded Eval & Latency on $P1_CKPT ==="
$PY scripts/eval_p1_ee.py \
  --config "$WORK/p1_cfg.yaml" \
  --ckpt "$P1_CKPT" \
  --split_json "$SPLIT" \
  --output "results/sata_topolora/p1_ee_b12_16_seed_${SEED}_${BUDGET}_eval.json"

echo "=== [seed=${SEED} ${BUDGET}] ALL STEPS COMPLETED ==="
