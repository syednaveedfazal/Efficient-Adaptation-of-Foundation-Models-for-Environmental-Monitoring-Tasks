#!/bin/bash
# Experiment 1 (24L -> 12L ladder) on m-SA-crop-type, 5 classes. Plan: results/sa_crop/LADDER_PLAN.md
#
#   bash scripts/sa_crop/submit_ladder.sh teachers   # 24L LoRA r8 baseline/teacher, patience 30, 3 seeds x 4 budgets
#   bash scripts/sa_crop/submit_ladder.sh phaseA     # Lean: S0, C, S3-first12 at 10%, 3 seeds (S3f waits for its teacher)
#   ARMS=full bash ... phaseA                       # all 7 student arms (original full ladder)
#   bash scripts/sa_crop/submit_ladder.sh phaseB     # S0, C, S3-first12 at 1/25/100%, 3 seeds
#
# Env: SEEDS (default "42 123 456"), EXCLUDE (default node-02: faulty GPU), DRY=1 to print only.
set -euo pipefail
cd "$(dirname "$0")/../.."

SEEDS="${SEEDS:-42 123 456}"
EXCLUDE="${EXCLUDE:-node-02}"
CFG=configs/sa_crop/ladder
CKPT=results/checkpoints/sa_crop_ladder

part_for() {  # 100% runs can exceed A40devel's 1 h limit
  if [ "$1" = "100" ]; then echo "A40short 03:00:00"; else echo "A40devel 01:00:00"; fi
}

sub() {  # sub <job-name> <config> <seed> <budget> [dependency-jobid]
  local name=$1 cfg=$2 seed=$3 budget=$4 dep=${5:-}
  read -r part time <<<"$(part_for "$budget")"
  local args=(--parsable --partition="$part" --time="$time" --exclude="$EXCLUDE" --job-name="$name"
              --export=ALL,CONFIG="$cfg",SPLIT="data/splits/sa_crop/seed_${seed}/split_${budget}pct.json")
  [ -n "$dep" ] && args+=(--dependency="afterok:$dep")
  if [ -n "${DRY:-}" ]; then echo "sbatch ${args[*]} scripts/RunJob.sh" >&2; echo "DRY"; return; fi
  sbatch "${args[@]}" scripts/RunJob.sh
}

teacher_job() {  # id of a queued/running teacher job for seed/budget, or empty if its checkpoint exists
  local seed=$1 budget=$2
  if compgen -G "$CKPT/sa5_teacher_lora_r8_seed_${seed}_split_${budget}pct/*/*.ckpt" >/dev/null; then echo ""; return; fi
  squeue -u "$USER" -h -n "sa5T_s${seed}_${budget}" -o %i | head -1
}

case "${1:-}" in
  teachers)
    for s in $SEEDS; do for b in 001 010 025 100; do
      echo "teacher seed $s ${b}%: $(sub "sa5T_s${s}_${b}" "$CFG/teacher_24l_lora_r8.yaml" "$s" "$b")"
    done; done ;;
  phaseA)
    for s in $SEEDS; do
      t=$(teacher_job "$s" 010)
      for arm in s0_12l_nokd c_first12_nokd; do
        echo "seed $s $arm: $(sub "sa5_${arm%%_*}_s${s}_010" "$CFG/$arm.yaml" "$s" 010)"
      done
      kd_arms="s3_first12_12l"
      [ "${ARMS:-lean}" = "full" ] && kd_arms="s1_12l_kl s2_12l_kl_feat s2m_12l_kl_feat_mid s3_odd_12l s3_first12_12l"
      for arm in $kd_arms; do
        short=${arm%%_12l*}; [ "$short" = "s3_first12" ] && short=s3f
        echo "seed $s $arm (after teacher ${t:-done}): $(sub "sa5_${short}_s${s}_010" "$CFG/$arm.yaml" "$s" 010 "$t")"
      done
    done ;;
  phaseB)
    for s in $SEEDS; do for b in 001 025 100; do
      t=$(teacher_job "$s" "$b")
      echo "seed $s ${b}% s0: $(sub "sa5_s0_s${s}_${b}" "$CFG/s0_12l_nokd.yaml" "$s" "$b")"
      echo "seed $s ${b}% c:  $(sub "sa5_c_s${s}_${b}" "$CFG/c_first12_nokd.yaml" "$s" "$b")"
      echo "seed $s ${b}% s3f (after ${t:-done}): $(sub "sa5_s3f_s${s}_${b}" "$CFG/s3_first12_12l.yaml" "$s" "$b" "$t")"
    done; done ;;
  *) echo "usage: $0 teachers|phaseA|phaseB" >&2; exit 1 ;;
esac
