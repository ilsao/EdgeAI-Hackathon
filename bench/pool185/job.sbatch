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
finish_lift185() {
    rm -r -- "$SCRATCH_EVAL"
    END_TIME=$(date +%s)
    echo "========================================"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Total Cost: $((END_TIME - START_TIME)) s"
    echo "========================================"
}
trap finish_lift185 EXIT
echo "$SLURM_JOB_ID on $(hostname) $*"
py="$KV_WORK/env/bin/python"
export KV_PROFILE=blend
export PYTHONPATH="$PWD/bench/redistribute185:$PWD/bench/lift185:$PWD/bench/fit176:$PWD/bench/response175:$PWD/bench:$PWD/bench/fixed:$PWD/bench/distill:$PWD/bench/ruler:$KV_WORK/ruler/packages"
run_local_stage() {
    local which=$1
    shift
    case "$which" in
        peer|book|pooldev|output|wide|score|prepare|correct|ranking|latent|covar|validate)
            "$py" -u "bench/pool185/$which.py" "$@" ;;
        *) echo "Unknown development stage"; return 1 ;;
    esac
}
if [[ "$1" != chain ]];then
    run_local_stage "$@"
    exit 0
fi
shift
ctl="$KV_WORK/pool185/queue-$SLURM_ARRAY_JOB_ID"
mkdir -p "$ctl"
for seq in {0..10}; do
    if [[ "$seq" != 0 ]];then
        until_at=$((SECONDS+225))
        next="$ctl/$seq.stage"
        while [[ ! -f "$next" && ! -f "$ctl/stop" && "$SECONDS" -lt "$until_at" ]];do sleep 4;done
        if [[ -f "$ctl/stop" || ! -f "$next" ]];then break;fi
        if [[ ${SLURM_JOB_END_TIME:-0} -gt 0 && $((SLURM_JOB_END_TIME-$(date +%s))) -lt 480 ]];then break;fi
        read -r -a args < "$next"
        set -- "${args[@]}"
    fi
    echo "STAGE $seq $* $(date -Is)"
    if run_local_stage "$@";then
        touch "$ctl/$seq-$SLURM_ARRAY_TASK_ID.done"
    else
        touch "$ctl/$seq-$SLURM_ARRAY_TASK_ID.failed"
    fi
done

