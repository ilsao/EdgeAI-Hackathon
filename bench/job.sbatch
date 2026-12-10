#!/bin/bash
#SBATCH --job-name=test
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=4:00:00
#SBATCH --output=slurm-%A_%a.out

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
    channels-check) "$PY" bench/channel_calibrate.py check ;;
    channels-calibrate) "$PY" bench/channel_calibrate.py calibrate ;;
    channels-freeze) "$PY" bench/channel_calibrate.py freeze ;;
    channels-report) "$PY" bench/channel_report.py ;;
    prepare) "$PY" bench/prepare.py ;;
    calibrate) "$PY" bench/calibrate.py ;;
    bilingual-calibration) "$PY" bench/calibrate.py --bilingual ;;
    calibrate-scale) "$PY" bench/calibration_scale.py "$2" ;;
    english192-report) "$PY" bench/english192_report.py ;;
    scale-report) "$PY" bench/scale_report.py ;;
    smoke|evaluate|bilingual|scale|english192|frontier|frontier3|packed|channels)
        "$PY" bench/evaluate.py "$1" encode
        if [[ "$1" == frontier* ]]; then "$PY" bench/frontier_lossless.py "$1"; fi
        "$PY" bench/evaluate.py "$1" decode ;;
    check) "$PY" bench/check_codec.py ;;
    bilingual-report) "$PY" bench/bilingual_report.py ;;
    packed-report) "$PY" bench/frontier_report.py --packed ;;
    frontier-all-report) "$PY" bench/frontier_report.py --all ;;
    frontier-report) "$PY" bench/frontier_report.py ;;
    report) "$PY" bench/report.py ;;
esac
