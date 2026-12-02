#!/bin/bash
# Resubmit a depth/merge job that died of the node-02 ECC fault. Usage: resubmit_failed.sh <jobid>
set -euo pipefail
cd "$(dirname "$0")/../.."
jid=$1
grep -q "uncorrectable ECC" "logs/dm_${jid}.err" 2>/dev/null || { echo "job $jid: not an ECC failure, not resubmitting"; exit 0; }
eval "$(grep -m1 '^Job .* | configs/' "logs/dm_${jid}.out" | sed -E 's/.*\| (configs[^ ]+) \| ([^ ]+) \| (.*) k=([0-9]+) sched=([a-z]+)$/CONFIG=\1 SPLIT=\2 MODEL="\3" K=\4 SCHED=\5/')"
cfg=$(basename "$CONFIG" .yaml); seed=$(basename "$(dirname "$SPLIT")" | sed 's/seed_//'); budget=$(basename "$SPLIT" .json | sed -E 's/split_([0-9]+)pct/\1/')
echo "$cfg $budget $seed $K $SCHED $MODEL" | bash scripts/depth_merge/submit.sh
