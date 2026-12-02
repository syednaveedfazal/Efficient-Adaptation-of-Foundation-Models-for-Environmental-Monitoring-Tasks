#!/bin/bash
# KD ladder, phase 1: 24L teachers + S0 / S1 / S2 students, 3 seeds, one label budget.
#
#   BUDGET=010 bash scripts/kd_ladder/submit_s0_s2.sh      # 10% labels (default)
#   BUDGET=005 bash scripts/kd_ladder/submit_s0_s2.sh      # 5% low-label check
#
# Teachers are selected on data/splits/val_dev.json and scored on val_test.json.
# S1/S2 of seed s wait for (afterok) the teacher of seed s; S0 needs no teacher.
# NOTE: teacher_ckpt in s1/s2 configs hard-codes split_010pct; for 5% pass a
# per-budget config (not yet written) before running BUDGET=005.
set -euo pipefail
cd "$(dirname "$0")/../.."

BUDGET="${BUDGET:-010}"
SEEDS="${SEEDS:-42 123 456}"
PARTITION="${PARTITION:-A40short}"
TIME="${TIME:-03:00:00}"
CFG=configs/kd_ladder

if [ "$BUDGET" != "010" ]; then
  echo "Only BUDGET=010 is wired up (teacher_ckpt pattern is split_010pct)." >&2
  exit 1
fi

sub() {  # sub <job-name> <config> <split> [dependency]
  local dep=()
  [ -n "${4:-}" ] && dep=(--dependency="afterok:$4")
  sbatch --parsable --partition="$PARTITION" ${EXCLUDE:+--exclude="$EXCLUDE"} --time="$TIME" --job-name="$1" "${dep[@]}" \
    --export=ALL,CONFIG="$2",SPLIT="$3" scripts/RunJob.sh
}

for s in $SEEDS; do
  split="data/splits/seed_${s}/split_${BUDGET}pct.json"
  t=$(sub "kdT_s${s}" "$CFG/teacher_24l_lora_r8.yaml" "$split")
  s0=$(sub "kdS0_s${s}" "$CFG/s0_12l_nokd.yaml" "$split")
  s1=$(sub "kdS1_s${s}" "$CFG/s1_12l_kl.yaml" "$split" "$t")
  s2=$(sub "kdS2_s${s}" "$CFG/s2_12l_kl_feat.yaml" "$split" "$t")
  echo "seed $s: teacher=$t S0=$s0 S1=$s1 (after $t) S2=$s2 (after $t)"
done
