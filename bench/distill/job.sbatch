#!/bin/bash
#SBATCH --job-name=test
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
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
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export SCRATCH_EVAL=$(mktemp -d "${TMPDIR:-/tmp}/distill.XXXXXXXX")
export TMPDIR="$SCRATCH_EVAL"
finish() {
    rm -r -- "$SCRATCH_EVAL"
    END_TIME=$(date +%s)
    echo "========================================"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Total Cost: $((END_TIME - START_TIME)) s"
    echo "========================================"
}
trap finish EXIT
echo "$SLURM_JOB_ID on $(hostname) $*"
export PYTHONDONTWRITEBYTECODE=1
py="$KV_WORK/env/bin/python"
export KV_PROFILE=distill PROSE_JOB=${PROSE_JOB:-1016936} PYTORCH_ALLOC_CONF=expandable_segments:True
if [[ "$1" == holdout ]]; then
    for phase in prepare encode decode grade; do
        "$py" -u bench/transfer/frozen.py "$phase" "$2"
    done
elif [[ "$1" == frozen || "$1" == metrics ]]; then
    "$py" -u "bench/transfer/$1.py" "${@:2}"
elif [[ "$1" == verify ]]; then
    for phase in encode decode; do
        "$py" -u bench/transfer/verify.py "$phase" distill
    done
elif [[ "$1" == proxy ]]; then
    for phase in prepare encode decode; do
        "$py" -u bench/distill/proxy.py "$phase" "${@:2}"
    done
else
    "$py" -u "bench/distill/$1.py" "${@:2}"
fi
