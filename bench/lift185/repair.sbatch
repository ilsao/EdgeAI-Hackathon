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
# Resume the missing stages of an array on a new node. Preserve the new source directory.
set -u
shard="$SLURM_ARRAY_TASK_ID"
source_id="$1"
[[ "$source_id" =~ ^[0-9]+$ && "$shard" == 4 ]]
original="$KV_WORK/lift185/$source_id"
fresh="$KV_WORK/lift185/$SLURM_ARRAY_JOB_ID"
record_file() {
    test -s "$fresh/$1"
    cp -n "$fresh/$1" "$original/$1"
    cmp "$fresh/$1" "$original/$1"
    sha256sum "$original/$1"
}
if [[ ! -f "$original/wire-$shard.json" ]]; then
    "$py" -u bench/lift185/smoke185.py "$source_id"
    record_file "wire-$shard.json"
fi
for args in 'probe185 head 4' 'direct185 pursuit 5' 'tune185 direction 5' 'dev185 plus 4'; do
    read -r runner trial count <<< "$args"
    if [[ ! -f "$original/$trial-$shard.json" ]]; then
        if [[ "$trial" == plus ]]; then
            "$py" -u bench/lift185/dev185.py plus "$source_id" "$trial" "$count"
        else
            "$py" -u "bench/lift185/$runner.py" "$source_id" "$trial" "$count"
        fi
        record_file "$trial-$shard.json"
    fi
done
if [[ ! -f "$original/affine-$shard.pt" ]]; then
    "$py" -u bench/lift185/train185.py 20
    record_file "affine-$shard.pt"
fi
