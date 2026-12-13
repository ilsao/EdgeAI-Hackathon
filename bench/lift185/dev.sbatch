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
export SCRATCH_EVAL=$(mktemp -d "${TMPDIR:-/tmp}/lift185.XXXXXXXX")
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
export PYTHONPATH="$PWD/bench/fit176:$PWD/bench/response175:$PWD/bench:$PWD/bench/fixed:$PWD/bench/distill:$PWD/bench/ruler:$KV_WORK/ruler/packages"
# Keep the allocation only while adjacent development stages are being prepared.
# Queue entries are enumerated experiment names, with no arbitrary shell commands.
ctl="$KV_WORK/lift185/queue-$SLURM_ARRAY_JOB_ID"
mkdir -p "$ctl"
run_stage() {
    local stage=$1
    shift
    echo "STAGE $stage $* $(date -Is)"
    case "$stage" in
        cache185|probe185|direct185|cross185|tune185|dev185|smoke185|budget185|key185|refine185|full185|prepare185|study185|online185)
            "$py" -u "bench/lift185/$stage.py" "$@" ;;
        *) echo "Unknown stage"; return 1 ;;
    esac
}
run_stage "$@"
touch "$ctl/0-$SLURM_ARRAY_TASK_ID.done"
for seq in {1..12}; do
    next="$ctl/$seq.stage"
    until_at=$((SECONDS+360))
    while [[ ! -f "$next" && ! -f "$ctl/stop" && $SECONDS -lt $until_at ]]; do sleep 4; done
    if [[ ! -f "$next" || -f "$ctl/stop" ]]; then break; fi
    if [[ -n "$SLURM_JOB_END_TIME" && "$SLURM_JOB_END_TIME" -gt 0 && $((SLURM_JOB_END_TIME-$(date +%s))) -lt 500 ]]; then break; fi
    read -r -a args < "$next"
    if run_stage "${args[@]}"; then
        touch "$ctl/$seq-$SLURM_ARRAY_TASK_ID.done"
    else
        touch "$ctl/$seq-$SLURM_ARRAY_TASK_ID.failed"
    fi
done

