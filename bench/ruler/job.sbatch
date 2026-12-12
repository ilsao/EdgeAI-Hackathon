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
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export SCRATCH_EVAL=$(mktemp -d "${TMPDIR:-/tmp}/ruler.XXXXXXXX")
export TMPDIR="$SCRATCH_EVAL"
finish_ruler() {
    rm -r -- "$SCRATCH_EVAL"
    END_TIME=$(date +%s)
    echo "========================================"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Total Cost: $((END_TIME - START_TIME)) s"
    echo "========================================"
}
trap finish_ruler EXIT
echo "$SLURM_JOB_ID on $(hostname) $*"
py="$KV_WORK/env/bin/python"
if [[ "$1" == run ]]; then
    if [[ "${3:-}" == --changed ]]; then export RULER_CHANGED=1; else export RULER_CHANGED=0; fi
    for phase in encode decode grade; do
        "$py" -u bench/ruler/evaluate_ruler.py "$phase" "$2"
    done
else
    PYTHONPATH="$KV_WORK/ruler/packages" "$py" -u "bench/ruler/$1.py" "${@:2}"
fi
