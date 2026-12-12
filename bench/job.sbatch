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
    prompt-audit|prompt-original-delayed|full-positions)
        AUDIT_TMP=$(mktemp -d "${TMPDIR:-/tmp}/kv-prompt.XXXXXXXX")
        export AUDIT_TMP
        conditions=(original compact delayed)
        if [[ "$1" == prompt-original-delayed ]]; then conditions=(original_delayed); fi
        flags=()
        if [[ "$1" == full-positions ]]; then
            conditions=(original original_delayed compact delayed)
            flags+=(--full-positions)
            if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then "$PY" bench/check_full_positions.py; fi
        fi
        for condition in "${conditions[@]}"; do
            "$PY" bench/prompt_audit.py encode "$condition" "${flags[@]}"
            "$PY" bench/prompt_audit.py decode "$condition" "${flags[@]}"
        done
        rm -r -- "$AUDIT_TMP" ;;
    highrate-split-freeze)
        "$PY" bench/highrate/report.py "$3" "$4" --stage confirmation
        "$PY" bench/highrate/split_pq.py freeze "$2" ;;
    kvstack-distortion) "$PY" bench/kvzip_stack/distortion.py ;;
    kvstack-split) "$PY" bench/kvzip_stack/new_split.py ;;
    kvstack-eval|kvstack-smoke|kvstack-stress)
        export AUDIT_TMP=$(mktemp -d "${TMPDIR:-/tmp}/kv-stack.XXXXXXXX")
        for phase in prepare encode decode; do
            "$PY" bench/kvzip_stack/evaluate_stack.py "$phase" "${@:2}"
        done
        rm -r -- "$AUDIT_TMP" ;;
    kvstack-freeze) "$PY" bench/kvzip_stack/freeze.py "$2" ;;
    highrate-fast-check) "$PY" bench/highrate/fast.py check ;;
    highrate-audit-set) "$PY" bench/highrate/holdout.py audit ;;
    highrate-extension-freeze) "$PY" bench/highrate/extension.py freeze "$2" ;;
    highrate-confirm-set) "$PY" bench/highrate/holdout.py confirm ;;
    highrate-entropy) "$PY" bench/highrate/entropy_ablation.py ;;
    highrate-export) "$PY" bench/highrate/export.py ;;
    highrate-screen) "$PY" bench/highrate/screen.py ;;
    highrate-holdout) "$PY" bench/highrate/holdout.py ;;
    highrate-allocate) "$PY" bench/highrate/allocate.py ;;
    highrate-collect|highrate-train) "$PY" bench/highrate/train.py "${1#highrate-}" ;;
    highrate-freeze)
        "$PY" bench/highrate/report.py "${@:2}" --stage dev
        "$PY" bench/highrate/freeze.py ;;
    highrate-verify)
        export AUDIT_TMP=$(mktemp -d "${TMPDIR:-/tmp}/kv-verify.XXXXXXXX")
        "$PY" bench/highrate/verify.py encode
        "$PY" bench/highrate/verify.py decode
        rm -r -- "$AUDIT_TMP" ;;
    highrate-eval)
        export AUDIT_TMP=$(mktemp -d "${TMPDIR:-/tmp}/kv-highrate.XXXXXXXX")
        if [[ "$2" == final* ]]; then "$PY" bench/highrate/eval.py prepare "$2"; fi
        "$PY" bench/highrate/eval.py encode "$2"
        "$PY" bench/highrate/eval.py decode "$2"
        rm -r -- "$AUDIT_TMP" ;;
    d2o-merge-check) "$PY" bench/d2o_check.py merge ;;
    razor-mix-check) "$PY" bench/razor_mix_check.py ;;
    razor-puzzle-check) "$PY" bench/razor_puzzle_check.py ;;
    razor-factor-check) "$PY" bench/razor_factor_check.py ;;
    razor-stack-check) "$PY" bench/razor_stack_check.py ;;
    razor-stack-audit) "$PY" bench/razor_stack_audit.py ;;
    guard-entropy)
        AUDIT_TMP=$(mktemp -d "${TMPDIR:-/tmp}/kv-guard-entropy.XXXXXXXX")
        export AUDIT_TMP
        "$PY" bench/guard_entropy.py encode
        "$PY" bench/guard_entropy.py decode
        rm -r -- "$AUDIT_TMP" ;;
    guard-transforms-eval|razor-stack-eval|razor-mix-eval|razor-puzzle-eval|razor-factor-eval)
        variant=${1%-eval}
        AUDIT_TMP=$(mktemp -d "${TMPDIR:-/tmp}/kv-${variant}.XXXXXXXX")
        export AUDIT_TMP
        "$PY" bench/kvtc_eval.py encode "--$variant"
        "$PY" bench/kvtc_eval.py decode "--$variant"
        rm -r -- "$AUDIT_TMP" ;;
    papers-check) "$PY" bench/papers_check.py ;;
    papers-eval)
        AUDIT_TMP=$(mktemp -d "${TMPDIR:-/tmp}/kv-papers.XXXXXXXX")
        export AUDIT_TMP
        "$PY" bench/kvtc_eval.py encode --papers
        "$PY" bench/kvtc_eval.py decode --papers
        rm -r -- "$AUDIT_TMP" ;;
    razor-probe) "$PY" bench/razor_probe.py ;;
    d2o-check) "$PY" bench/d2o_check.py ;;
    d2o-eval)
        AUDIT_TMP=$(mktemp -d "${TMPDIR:-/tmp}/kv-d2o.XXXXXXXX")
        export AUDIT_TMP
        "$PY" bench/d2o_eval.py encode
        "$PY" bench/d2o_eval.py decode
        rm -r -- "$AUDIT_TMP" ;;
    kvtc-check) "$PY" bench/kvtc_check.py ;;
    kvtc-eval)
        AUDIT_TMP=$(mktemp -d "${TMPDIR:-/tmp}/kv-kvtc.XXXXXXXX")
        export AUDIT_TMP
        "$PY" bench/kvtc_eval.py encode
        "$PY" bench/kvtc_eval.py decode
        rm -r -- "$AUDIT_TMP" ;;
    kvtc-calibrate) "$PY" bench/kvtc_calibrate.py ;;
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
