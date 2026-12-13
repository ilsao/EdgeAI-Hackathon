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
export SCRATCH_EVAL=$(mktemp -d "${TMPDIR:-/tmp}/proxy.XXXXXXXX")
export TMPDIR="$SCRATCH_EVAL"
finish_proxy() {
    rm -r -- "$SCRATCH_EVAL"
    END_TIME=$(date +%s)
    echo "========================================"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')  "
    echo "Total Cost: $((END_TIME - START_TIME)) s"
    echo "========================================"
}
trap finish_proxy EXIT
export PYTHONPATH="$PWD/bench:$PWD/bench/distill:$KV_WORK/ruler/packages"
py="$KV_WORK/env/bin/python"
case "$1" in
    run)
        for phase in encode decode grade; do
            "$py" -u bench/oj_proxy/run.py "$phase" "${@:2}"
        done ;;
    prepare|report|regression|check|viewer)
        "$py" -u "bench/oj_proxy/$1.py" "${@:2}" ;;
    *) exit 2 ;;
esac
