#!/bin/bash
#SBATCH --job-name=test
#SBATCH --account=ACD115198
#SBATCH --partition=16gpus
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=8
#SBATCH --gpus-per-task=1
#SBATCH --mem=720G
#SBATCH --time=4:00:00
#SBATCH --output=logs/slurm/slurm-%j.out
source "$HOME/.bashrc"
set -eo pipefail
echo "========================================"
echo "Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
START_TIME=$(date +%s)
hostname
timeout 5s sinfo -a -h -o '%P %D %t'|grep '^16gpus ' || true
export KV_SEQUENCE=standalone
export SLURM_ARRAY_JOB_ID="$SLURM_JOB_ID-auto"
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
test -s "$KV_WORK/auto-v1/plan.json"
test ! -f "$KV_WORK/auto-v1/drain"
echo "Task logs logs/slurm/slurm-${SLURM_JOB_ID}-rank%t.out"
srun --wait=0 --nodes=2 --ntasks="$SLURM_NTASKS" --gpus-per-task=1 --gpu-bind=single:1 --output="logs/slurm/slurm-${SLURM_JOB_ID}-rank%t.out" --error="logs/slurm/slurm-${SLURM_JOB_ID}-rank%t.err" bash bench/auto/pool.sh startpool
END_TIME=$(date +%s)
echo "========================================"
echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Total Cost: $((END_TIME - START_TIME)) s"
echo "========================================"

