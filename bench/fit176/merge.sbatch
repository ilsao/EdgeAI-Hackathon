#!/bin/bash
#SBATCH --job-name=test
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu,8gpus
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=4:00:00
#SBATCH --time-min=00:04:00
#SBATCH --mem=32G
#SBATCH --array=0
#SBATCH --output=logs/slurm/slurm-%A_%a.out

# Arguments are the validation job, followed by the 16 LongBench source
# array IDs in shard order. A new directory preserves all original records.
set -eo pipefail
source "$HOME/.bashrc"
echo "========================================"
echo "Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
START_TIME=$(date +%s)
finish_merge() {
    END_TIME=$(date +%s)
    echo "========================================"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Total Cost: $((END_TIME - START_TIME)) s"
    echo "========================================"
}
trap finish_merge EXIT
[[ $# == 17 && "$1" =~ ^[0-9]+$ ]]
validation=$1
shift
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
root="$KV_WORK/rate174"
merged="$SLURM_ARRAY_JOB_ID"
mkdir "$root/$merged"
shard=0
for job in "$@"; do
    [[ "$job" =~ ^[0-9]+$ ]]
    source_json="$root/$job/$shard.json"
    dest="$root/$merged/$shard.json"
    test -s "$source_json"
    cp "$source_json" "$dest"
    cmp "$source_json" "$dest"
    sha256sum "$source_json"
    shard=$((shard + 1))
done
bash bench/fit176/job.sbatch long report "$merged"
bash bench/fit176/job.sbatch audit "$validation" "$merged"
bash bench/fit176/job.sbatch compare176
