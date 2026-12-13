#!/bin/bash
#SBATCH --job-name=test
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=4:00:00
#SBATCH --time-min=00:30:00
#SBATCH --mem=96G
#SBATCH --output=logs/slurm/slurm-%A_%a.out
source "$HOME/.bashrc"
set -eo pipefail
umask 077
echo "========================================"
echo "Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
START_TIME=$(date +%s)
echo "$SLURM_JOB_ID $(hostname) $*"
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
export KV_PROFILE=blend HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
export SCRATCH_EVAL=$(mktemp -d "${TMPDIR:-/tmp}/v13.XXXXXXXX")
export TMPDIR="$SCRATCH_EVAL"
finish_v13() {
    rm -r -- "$SCRATCH_EVAL"
    END_TIME=$(date +%s)
    echo "========================================"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')  "
    echo "Total Cost: $((END_TIME - START_TIME)) s"
    echo "========================================"
}
trap finish_v13 EXIT
export PYTHONPATH="$PWD/bench/oj_proxy:$PWD/bench:$PWD/bench/distill:$KV_WORK/ruler/packages"
py="$KV_WORK/env/bin/python"
case "$1" in
    run)
        for phase in encode decode grade; do
            "$py" -u bench/v13/paired.py "$phase" "${@:2}"
        done ;;
    stress)
        for phase in encode decode; do
            "$py" -u bench/v13/stress.py "$phase" "$2"
        done ;;
    lb_run)
        for phase in encode decode grade; do
            "$py" -u bench/v13/lb_run.py "$phase"
        done ;;
    summarize|calibrate|lbplan|lbsummary)
        "$py" -u "bench/v13/$1.py" "${@:2}" ;;
    *) exit 2 ;;
esac
