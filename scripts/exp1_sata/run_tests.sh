#!/bin/bash
#SBATCH --job-name=e1_tests
#SBATCH --partition=A40devel
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=00:15:00
#SBATCH --output=results/exp1_sata/logs/slurm/%x_%j.out
# Full tests/test_sata_merge.py, split into independent parts that run side by side on one GPU.
# Same tests as `pytest -q tests/test_sata_merge.py`; the last part runs everything the others do not name.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate p29
export TMPDIR="$HOME/p29_tmp/tests_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
A="labels_are_five_classes and train"
B="labels_are_five_classes and not train"
C="keep_ratio_one or exp1b"
D="not labels_are_five_classes and not keep_ratio_one and not exp1b"
pids=()
i=0
for k in "$A" "$B" "$C" "$D"; do
  pytest -q -p no:cacheprovider tests/test_sata_merge.py -k "$k" > "$TMPDIR/part$i.log" 2>&1 &
  pids+=($!); i=$((i + 1))
done
status=0
for j in "${!pids[@]}"; do
  wait "${pids[$j]}" || status=1
  # the summary line is searched for, not tailed: worker temp folders on NFS can print harmless cleanup errors after it
  echo "── part $j: $(grep -E '[0-9]+ (passed|failed|error)' "$TMPDIR/part$j.log" | tail -1)"
  grep -E '^(FAILED|ERROR|E  )' "$TMPDIR/part$j.log" | head -n "${TAIL:-20}"
done
echo "status=$status"
exit $status
