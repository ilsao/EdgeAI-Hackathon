#!/bin/bash
# Re-run the paired local control on the frozen sample without changing either submission.
set -euo pipefail
plan=${1:?Requires the ID of a completed, approved cohort}
previous=${PREVIOUS_JOB:-}
submit_evaluation() {
    local shards="$1" profile="$2"
    shift 2
    hostname
    sinfo -a -o "%P %a %G" | grep h200_256gpu
    local dependencies=()
    if [[ -n "$previous" ]]; then
        dependencies=("--dependency=afterok:$previous")
    fi
    previous=$(sbatch --parsable "${dependencies[@]}" --array="$shards" --export=ALL,STUDY="$profile" bench/blend/job.sbatch "$@")
    previous=${previous%%;*}
    printf 'Job %s  logs/slurm/slurm-%s_<shard>.out\n' "$previous" "$previous"
}
squeue -u "$USER"
submit_evaluation 0 blend audit "$plan"
for profile in blend blend100; do
    submit_evaluation 0 "$profile" verify
    submit_evaluation 0-15 "$profile" holdout "$plan"
    if [[ "$profile" == blend ]]; then
        primary="$previous"
    else
        secondary="$previous"
    fi
done
submit_evaluation 0 blend metrics "$plan" "$primary"
submit_evaluation 0 blend100 metrics "$plan" "$secondary"
submit_evaluation 0 blend pairing

