#!/bin/bash
#SBATCH --job-name=test
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=00:15:00
#SBATCH --mem=90G
#SBATCH --output=logs/slurm/neural-%A_%a.log
source "$HOME/.bashrc"
set -eo pipefail
START_TIME=$(date +%s)
echo "========================================"
echo "Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export RESTORE_TMP=$(mktemp -d "${TMPDIR:-/tmp}/neural-restore.XXXXXXXX")
finish() {
    rm -r -- "$RESTORE_TMP"
    END_TIME=$(date +%s)
    echo "========================================"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Total Cost: $((END_TIME - START_TIME)) s"
    echo "========================================"
}
trap finish EXIT
if [[ "${1:-eval}" == "verify" ]]; then
    "$KV_WORK/env/bin/python" bench/neural_restore/verify.py
    exit
fi
entry=eval_restore.py
if [[ "${1:-eval}" == "planes" ]]; then entry=lossless.py; fi
for phase in prepare encode decode; do
    "$KV_WORK/env/bin/python" "bench/neural_restore/$entry" "$phase"
done
