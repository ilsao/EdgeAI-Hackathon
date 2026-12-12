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
export SCRATCH_EVAL=$(mktemp -d "${TMPDIR:-/tmp}/fixed.XXXXXXXX")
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
export PROSE_JOB=${PROSE_JOB:-1016936} PYTORCH_ALLOC_CONF=expandable_segments:True
export KV_PROFILE=${STUDY:-blend}
if [[ "$1" == verify ]]; then
    export KV_PROFILE=${2:-refined}
    [[ "$KV_PROFILE" =~ ^[a-z0-9_]+$ ]]
    mkdir -p bench/"$KV_PROFILE"
    if [[ -n "${RUFF_BIN:-}" && ! -f bench/"$KV_PROFILE"/freeze.json ]]; then
        "$RUFF_BIN" format highrate/submissions/"$KV_PROFILE"/compress.py
        "$RUFF_BIN" check highrate/submissions/"$KV_PROFILE"/compress.py
    fi
    "$py" -u bench/transfer/freeze.py
    for phase in encode decode; do
        "$py" -u bench/transfer/verify.py "$phase" "$KV_PROFILE"
    done
elif [[ "$1" == channel_dev || "$1" == cross_dev || "$1" == context_dev ]]; then
    for phase in prepare encode decode; do
        "$py" -u "bench/fixed/$1.py" "$phase" "${@:2}"
    done
elif [[ "$1" == run || "$1" == pinned || "$1" == compare ]]; then
    main=splits
    if [[ "$1" == pinned ]]; then main=pinned; fi
    if [[ "$1" == compare ]]; then main=compare; fi
    for phase in prepare encode decode grade; do
        "$py" -u "bench/fixed/$main.py" "$phase" "${@:2}"
    done
else
    "$py" -u "bench/fixed/$1.py" "${@:2}"
fi
