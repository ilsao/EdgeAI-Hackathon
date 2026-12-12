#!/bin/bash
#SBATCH --job-name=test
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=00:12:00
#SBATCH --mem=96G
#SBATCH --output=logs/slurm/slurm-%A_%a.out
source "$HOME/.bashrc"
set -eo pipefail
echo "========================================"
echo "Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
START_TIME=$(date +%s)
finish() {
    END_TIME=$(date +%s)
    echo "========================================"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Total Cost: $((END_TIME - START_TIME)) s"
    echo "========================================"
}
trap finish EXIT
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY="$KV_WORK/env/bin/python"
case "$1" in
  floor) "$PY" bench/dckv/floor_probe.py ;;
  train) "$PY" bench/dckv/train.py ;;
  eval)
    export DCKV_TMP=$(mktemp -d "${TMPDIR:-/tmp}/dckv.XXXXXXXX")
    for phase in prepare encode decode; do "$PY" bench/dckv/evaluate.py "$phase"; done
    rm -r -- "$DCKV_TMP" ;;
esac
