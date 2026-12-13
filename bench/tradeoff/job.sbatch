#!/bin/bash
#SBATCH --job-name=test
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=4:00:00
#SBATCH --mem=96G
#SBATCH --time-min=00:25:00
#SBATCH --output=logs/slurm/slurm-%A_%a.out

source "$HOME/.bashrc"
set -eo pipefail
echo "========================================"
echo "Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
START_TIME=$(date +%s)
echo "$SLURM_JOB_ID $(hostname) $*"
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
export KV_PROFILE=blend HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
export SCRATCH_EVAL=$(mktemp -d "${TMPDIR:-/tmp}/tradeoff.XXXXXXXX")
export TMPDIR="$SCRATCH_EVAL"
finish_tradeoff() {
    rm -r -- "$SCRATCH_EVAL"
    END_TIME=$(date +%s)
    echo "========================================"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')  "
    echo "Total Cost: $((END_TIME - START_TIME)) s"
    echo "========================================"
}
trap finish_tradeoff EXIT
export PYTHONPATH="$PWD/bench/residual202:$PWD/bench/fusion200:$PWD/bench/tangent199:$PWD/bench/refine198:$PWD/bench/spectrum197:$PWD/bench/key196:$PWD/bench/replay195:$PWD/bench/detail194:$PWD/bench/factor193:$PWD/bench/sentry192:$PWD/bench/guard191:$PWD/bench/focus188:$PWD/bench/pool185:$PWD/bench/redistribute185:$PWD/bench/lift185:$PWD/bench/fit176:$PWD/bench/response175:$PWD/bench:$PWD/bench/fixed:$PWD/bench/distill:$PWD/bench/ruler:$KV_WORK/ruler/packages"
py="$KV_WORK/env/bin/python"
case "$1" in
    evaluate)
        export FAST_START="$START_TIME"
        for phase in prepare encode decode grade; do
            "$py" -u bench/tradeoff/evaluate.py "$phase" "${@:2}"
        done ;;
    verify)
        for phase in encode decode; do
            "$py" -u bench/tradeoff/verify.py "$phase" "$2"
        done ;;
    dev) "$py" -u bench/tradeoff/screen.py "${@:2}" ;;
    report|summary)
        "$py" -u "bench/tradeoff/$1.py" "${@:2}" ;;
    *) exit 2 ;;
esac
