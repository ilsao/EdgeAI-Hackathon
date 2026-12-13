#!/bin/bash
#SBATCH --job-name=test
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu,8gpus
#SBATCH --mem=96G
#SBATCH --time-min=00:39:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=4:00:00
#SBATCH --output=logs/slurm/slurm-%A_%a.out
source "$HOME/.bashrc"
set -eo pipefail
echo "========================================"
echo "Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
START_TIME=$(date +%s)
echo "Shard $SLURM_ARRAY_TASK_ID from $SLURM_ARRAY_JOB_ID on $SLURM_JOB_PARTITION $(hostname)"
test -s bench/spectrum197/locked.json
if [[ "$1" != long ]]; then
    bash bench/spectrum197/check.sbatch validation
fi
if [[ "$1" != validation ]]; then
    bash bench/spectrum197/check.sbatch long valfull spectrum197
fi
END_TIME=$(date +%s)
echo "========================================"
echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Total Cost: $((END_TIME - START_TIME)) s"
echo "========================================"
