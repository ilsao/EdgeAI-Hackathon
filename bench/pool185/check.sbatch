#!/bin/bash
#SBATCH --job-name=test
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu,8gpus
#SBATCH --mem=96G
#SBATCH --time-min=00:25:00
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
export SCRATCH_EVAL=$(mktemp -d "${TMPDIR:-/tmp}/pool185.XXXXXXXX")
export TMPDIR="$SCRATCH_EVAL"
finish_pool185() {
    rm -r -- "$SCRATCH_EVAL"
    END_TIME=$(date +%s)
    echo "========================================"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Total Cost: $((END_TIME - START_TIME)) s"
    echo "========================================"
}
trap finish_pool185 EXIT
echo "$SLURM_JOB_ID on $(hostname) $*"
py="$KV_WORK/env/bin/python"
export KV_PROFILE=blend
export PYTHONPATH="$PWD/bench/redistribute185:$PWD/bench/lift185:$PWD/bench/fit176:$PWD/bench/response175:$PWD/bench:$PWD/bench/fixed:$PWD/bench/distill:$PWD/bench/ruler:$KV_WORK/ruler/packages"
if [[ "$1" == package ]];then
    "$py" -u bench/pool185/select185.py
    "$py" -u bench/pool185/packaging185.py write
    /work/$USER/edgeai-kv/uv-cache/archive-v0/lmR6oL3KjgmbwysZ/bin/ruff format highrate/submissions/pool185/compress.py
    /work/$USER/edgeai-kv/uv-cache/archive-v0/lmR6oL3KjgmbwysZ/bin/ruff check highrate/submissions/pool185/compress.py
    "$py" -u bench/pool185/packaging185.py record
    for phase in encode decode; do
        "$py" -u bench/pool185/verify.py "$phase" pool185
    done
elif [[ "$1" == long && "$2" != report ]]; then
    for phase in prepare encode decode grade; do
        "$py" -u "bench/pool185/long.py" "$phase" "${@:2}"
    done
elif [[ "$1" == validation ]]; then
    phases="encode decode grade"
    for phase in $phases; do
        "$py" -u "bench/pool185/$1.py" "$phase" "${@:2}"
    done
elif [[ "$1" == verify ]]; then
    for phase in encode decode; do
        "$py" -u "bench/pool185/$1.py" "$phase" "${@:2}"
    done
else
    "$py" -u "bench/pool185/$1.py" "${@:2}"
fi



