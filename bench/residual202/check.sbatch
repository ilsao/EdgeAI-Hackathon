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
export SCRATCH_EVAL=$(mktemp -d "${TMPDIR:-/tmp}/residual202.XXXXXXXX")
export TMPDIR="$SCRATCH_EVAL"
finish_residual202() {
    rm -r -- "$SCRATCH_EVAL"
    END_TIME=$(date +%s)
    echo "========================================"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Total Cost: $((END_TIME - START_TIME)) s"
    echo "========================================"
}
trap finish_residual202 EXIT
echo "$SLURM_JOB_ID on $(hostname) $*"
py="$KV_WORK/env/bin/python"
export KV_PROFILE=blend
export PYTHONPATH="$PWD/bench/fusion200:$PWD/bench/tangent199:$PWD/bench/refine198:$PWD/bench/spectrum197:$PWD/bench/key196:$PWD/bench/replay195:$PWD/bench/detail194:$PWD/bench/factor193:$PWD/bench/sentry192:$PWD/bench/guard191:$PWD/bench/focus188:$PWD/bench/pool185:$PWD/bench/redistribute185:$PWD/bench/lift185:$PWD/bench/fit176:$PWD/bench/response175:$PWD/bench:$PWD/bench/fixed:$PWD/bench/distill:$PWD/bench/ruler:$KV_WORK/ruler/packages"
if [[ "$1" == fast ]];then
    export FAST_START="$START_TIME"
    for phase in prepare encode decode grade;do "$py" -u bench/residual202/quick.py "$phase" "$2";done
    exit 0
fi
if [[ "$1" == long && "$2" != report ]];then
    for phase in prepare encode decode grade; do "$py" -u bench/residual202/long.py "$phase" "${@:2}"; done
    exit 0
elif [[ "$1" == validation ]];then
    for phase in encode decode grade; do "$py" -u bench/residual202/validation.py "$phase" "${@:2}"; done
    exit 0
fi
if [[ "$1" == verify ]]; then
    for phase in encode decode;do "$py" -u bench/residual202/verify.py "$phase" "${@:2}"; done
else
    "$py" -u "bench/residual202/$1.py" "${@:2}"
fi



