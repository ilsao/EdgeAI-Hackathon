#!/bin/bash
#SBATCH --job-name=test
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=4:00:00
#SBATCH --mem=96G
#SBATCH --output=logs/slurm/slurm-%A_%a.out
source "$HOME/.bashrc"
set -eo pipefail
umask 077
echo "========================================"
echo "Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
START_TIME=$(date +%s)
echo "$SLURM_JOB_ID $(hostname) $SLURM_ARRAY_TASK_ID"
export KV_WORK=/work/$USER/edgeai-kv
export KV_PROFILE=blend HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
export SCRATCH_EVAL=$(mktemp -d "/tmp/astra.XXXXXXXX")
export TMPDIR="$SCRATCH_EVAL"
finish_astra() {
    rm -r -- "$SCRATCH_EVAL"
    END_TIME=$(date +%s)
    echo "========================================"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')  "
    echo "Total Cost: $((END_TIME - START_TIME)) s"
    echo "========================================"
}
trap finish_astra EXIT
export PYTHONPATH="$PWD/bench/astra:$PWD/bench/v13:$PWD/bench/oj_proxy:$PWD/bench:$PWD/bench/distill:$KV_WORK/ruler/packages"
# Optional earlier cutoff, in Unix seconds. The Slurm time limit also applies.
export ASTRA_FINISH="${ASTRA_FINISH:-$((START_TIME + 14375))}"
export ASTRA_POOL="${ASTRA_POOL:-astra-v1}"
[[ "$ASTRA_POOL" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]
mkdir -m 700 -p "$KV_WORK/$ASTRA_POOL"
"$KV_WORK/env/bin/python" -u bench/astra/host.py
