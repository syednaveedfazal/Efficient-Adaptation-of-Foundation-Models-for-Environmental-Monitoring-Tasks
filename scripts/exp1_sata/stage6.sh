#!/bin/bash
# Stage 6 (evaluation only): token-budget curves for the chosen configuration, then their timings.
#   bash scripts/exp1_sata/stage6.sh D
# Four evaluation jobs run side by side (dataset x trained / post-hoc). The timing job starts after them, alone on
# the node as far as our own jobs are concerned, because single-image timings also depend on the CPU.
set -eu
cd "$(dirname "$0")/../.."
C="$1"; M=results/exp1_sata/manifests; CFG=configs/exp1_sata; PY=~/.conda/envs/p29/bin/python
R="1.0 0.75 0.6 0.4375 0.33 0.25"
ids=""
for ds in burn sacrop; do
  for part in trained posthoc; do
    $PY scripts/exp1_sata/make_manifest.py sweep --dataset $ds --chosen "$C" --part $part > $M/sweep_${ds}_$part.jsonl
    id=$(sbatch --parsable --job-name=e1_sweep_${ds}_$part --export=ALL,CMDS="python -u scripts/eval_kpis.py --manifest $M/sweep_${ds}_$part.jsonl --num_workers 6" scripts/exp1_sata/run_py.sh)
    echo "$id sweep $ds $part ($(wc -l < $M/sweep_${ds}_$part.jsonl) checkpoints x 6 keep ratios)"
    ids="$ids:$id"
  done
done
RAND="model.params.token_reduction.scorer=random"
CMDS="python -u scripts/bench_kpis.py --configs $CFG/burn_random_$C.yaml $CFG/burn_noadapter_$C.yaml $CFG/sacrop_random_$C.yaml $CFG/sacrop_noadapter_$C.yaml
python -u scripts/bench_kpis.py --keep_ratios $R --precisions bf16 --configs $CFG/burn_sata_$C.yaml $CFG/burn_random_$C.yaml $CFG/burn_noadapter_$C.yaml $CFG/sacrop_sata_$C.yaml $CFG/sacrop_random_$C.yaml $CFG/sacrop_noadapter_$C.yaml
python -u scripts/bench_kpis.py --keep_ratios $R --precisions bf16 --set $RAND --configs $CFG/burn_noadapter_$C.yaml $CFG/sacrop_noadapter_$C.yaml"
echo "$(sbatch --parsable --job-name=e1_bench6 --dependency=afterany$ids --export=ALL,CMDS="$CMDS" scripts/exp1_sata/run_py.sh) timings"
