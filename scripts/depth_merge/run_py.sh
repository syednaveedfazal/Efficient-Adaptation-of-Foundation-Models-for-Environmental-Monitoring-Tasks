#!/bin/bash
#SBATCH --job-name=dm_py
#SBATCH --partition=A40devel
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/dm_%j.out
#SBATCH --error=logs/dm_%j.err
# Generic depth/merge launcher: runs the shell command list in $CMDS (one per line)
# inside the p29 env with the same TMPDIR fix as scripts/RunJob.sh.
#   sbatch --export=ALL,CMDS="$(cat cmds.txt)" scripts/depth_merge/run_py.sh
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME at $(date)"
CONDA_PATH=$(conda info --base)
source "$CONDA_PATH/etc/profile.d/conda.sh"
conda activate p29
export TMPDIR="$HOME/p29_tmp/${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
nvidia-smi --query-gpu=name,memory.total --format=csv
status=0
while IFS= read -r cmd; do
  [ -z "$cmd" ] && continue
  echo ">>> $cmd"
  bash -c "$cmd" || status=$?
done <<< "$CMDS"
echo "Done at $(date) (status=$status)"
exit $status
