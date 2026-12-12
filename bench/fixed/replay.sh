#!/bin/bash
# Run a frozen codec against exactly one pinned split. Reports use fresh Job IDs.
set -euo pipefail
cd "$(dirname "$0")/../.."
split=${1:-dev}
profile=${2:-channelwise}
case "$split" in
    dev|validation) ;;
    *) echo 'Expected dev or validation' >&2; exit 2 ;;
esac
[[ "$profile" =~ ^[a-z0-9_]+$ && -s bench/"$profile"/freeze.json ]]
[[ -s highrate/submissions/"$profile"/assets.pt && -s highrate/submissions/"$profile"/compress.py ]]
mkdir -p logs/slurm bench/fixed/results
hostname
sinfo -a -o "%P %a %G" | grep h200_256gpu
jobs=$(squeue --all -h -u "$USER" -o "%i|%Z|%o")
if grep -F "$PWD/" <<<"$jobs" || grep -F "|$PWD|" <<<"$jobs"; then
    echo 'This project already has an active or pending job. Check the 16-GPU budget first.' >&2
    exit 1
fi
submit_fixed_split() {
    local array=$1
    shift
    local submission
    hostname
    sinfo -a -o "%P %a %G" | grep h200_256gpu
    submission=$(sbatch --parsable --array="$array" "${dependency[@]}" --export=ALL,STUDY=blend bench/fixed/job.sbatch "$@")
    job=${submission%%;*}
    printf 'Job %s  logs/slurm/slurm-%s_<shard>.out   %s\n' "$job" "$job" "$*" | tee -a logs/slurm/fixed-replay.log
    dependency=("--dependency=afterok:$job")
}
dependency=()
submit_fixed_split 0-15 run "$split" "$profile"
eval_job=$job
submit_fixed_split 0 summary "$split" "$eval_job" "$profile"
printf 'Report  bench/fixed/results/%s-%s.json\n' "$split" "$eval_job"
