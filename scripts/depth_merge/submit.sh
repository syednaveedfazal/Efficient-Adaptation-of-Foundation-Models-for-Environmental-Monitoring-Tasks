#!/bin/bash
# Submit depth/merge train+eval jobs from a plan on stdin, one run per line:
#   <config-name> <budget 001|010|025|050|100> <seed> <k> <schedule> <model label...>
# e.g.  echo "firstk8 010 42 8 none First-8 no KD" | bash scripts/depth_merge/submit.sh
# Skips runs whose slim checkpoint already exists. PARTITION / TIME override the defaults.
set -euo pipefail
cd "$(dirname "$0")/../.."
PARTITION="${PARTITION:-A40short}"
TIME="${TIME:-04:00:00}"
while read -r cfg budget seed k sched label; do
  [ -z "${cfg:-}" ] && continue
  case "$cfg" in \#*) continue;; esac
  config="configs/depth_merge/${cfg}.yaml"
  split="data/splits/seed_${seed}/split_${budget}pct.json"
  [ -f "$config" ] && [ -f "$split" ] || { echo "missing $config or $split" >&2; exit 1; }
  run="dm_${cfg}_seed_${seed}_split_${budget}pct"
  if ls results/checkpoints/depth_merge/"$run"/epoch=*/*.ckpt >/dev/null 2>&1; then
    echo "skip $run (checkpoint exists)"; continue
  fi
  if squeue -u "$USER" -h -o %j | grep -qx "dm_${cfg}_${budget}_${seed}"; then
    echo "skip $run (already queued/running)"; continue
  fi
  jid=$(sbatch --parsable --partition="$PARTITION" --time="$TIME" ${EXCLUDE:+--exclude="$EXCLUDE"} --job-name="dm_${cfg}_${budget}_${seed}" \
        --export=ALL,CONFIG="$config",SPLIT="$split",MODEL="$label",K="$k",SCHED="$sched" \
        scripts/depth_merge/train_eval.sh)
  echo "$jid $run"
done
