#!/bin/bash
#SBATCH --job-name=e1_py
#SBATCH --partition=A40devel
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=results/exp1_sata/logs/slurm/%x_%j.out
#SBATCH --error=results/exp1_sata/logs/slurm/%x_%j.err
# Run the shell commands in $CMDS (one per line) in the p29 environment on one GPU.
#   sbatch --job-name=e1_bench --export=ALL,CMDS="python scripts/bench_kpis.py --configs ..." scripts/exp1_sata/run_py.sh
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME at $(date)"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate p29
export TMPDIR="$HOME/p29_tmp/${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
nvidia-smi --query-gpu=name,uuid --format=csv,noheader
status=0
while IFS= read -r cmd; do
  [ -z "$cmd" ] && continue
  echo ">>> $cmd"
  bash -c "$cmd" || status=$?
done <<< "$CMDS"
echo "Done at $(date) (status=$status)"
exit $status
