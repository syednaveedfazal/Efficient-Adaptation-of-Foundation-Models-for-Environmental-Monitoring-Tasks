#!/bin/bash
# Submit train + eval jobs from a plan on stdin, one run per line:
#   <config-name> <budget 001|010|025|100> <seed> <model label...>
# e.g.  echo "burn_sata_B 010 42 SATA-Merge B" | bash scripts/exp1_sata/submit.sh
# Skips runs that already have a checkpoint or are queued. 1-25% runs take 10-35 min and fit A40devel's 1 h limit.
# Env: PARTITION / TIME override the defaults, EXCLUDE (default node-02: faulty GPU), DRY=1 prints only,
# DEPEND=afterok:<jobid> starts the runs only after that job (e.g. the tests) has succeeded.
set -euo pipefail
cd "$(dirname "$0")/../.."
EXCLUDE="${EXCLUDE-node-02}"
while read -r cfg budget seed label; do
  [ -z "${cfg:-}" ] && continue
  case "$label" in *,*) echo "no commas in the model label (sbatch --export cuts there): $label" >&2; exit 1;; esac
  config="configs/exp1_sata/${cfg}.yaml"
  case "$cfg" in burn_*) root=data/splits;; sacrop_*) root=data/splits/sa_crop;; *) echo "unknown dataset: $cfg" >&2; exit 1;; esac
  split="$root/seed_${seed}/split_${budget}pct.json"
  [ -f "$config" ] && [ -f "$split" ] || { echo "missing $config or $split" >&2; exit 1; }
  run="e1_${cfg}_seed_${seed}_split_${budget}pct"
  name="e1_${cfg}_${budget}_${seed}"
  if compgen -G "results/exp1_sata/checkpoints/$run/epoch=*/*.ckpt" >/dev/null; then echo "skip $run (checkpoint exists)"; continue; fi
  if squeue -u "$USER" -h -o %j | grep -qx "$name"; then echo "skip $run (queued or running)"; continue; fi
  case "$budget" in 100) part=A40short; time=02:30:00;; 025) part=A40devel; time=01:00:00;; *) part=A40devel; time=00:40:00;; esac
  args=(--parsable --partition="${PARTITION:-$part}" --time="${TIME:-$time}" --job-name="$name"
        --export=ALL,CONFIG="$config",SPLIT="$split",MODEL="$label")
  [ -n "$EXCLUDE" ] && args+=(--exclude="$EXCLUDE")
  [ -n "${DEPEND:-}" ] && args+=(--dependency="$DEPEND" --kill-on-invalid-dep=yes)
  if [ -n "${DRY:-}" ]; then echo "sbatch ${args[*]}"; continue; fi
  echo "$(sbatch "${args[@]}" scripts/exp1_sata/train_eval.sh) $run"
done
