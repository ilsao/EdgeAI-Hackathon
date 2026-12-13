#!/bin/bash
# Invoked after all model processes of the original sbatch step exit.
set -euo pipefail
umask 077
job=${SLURM_JOB_ID:?}
rank=${SLURM_PROCID:?}
count=${SLURM_NTASKS:?}
root="bench/retained/runs/$job"
[[ "$count" == 16 && -O "$root" && -f "$root/enabled" ]]
export SLURM_ARRAY_TASK_ID="$rank"
export SLURM_ARRAY_TASK_COUNT="$count"
export SLURM_ARRAY_JOB_ID="$job"
printf -v index '%02d' "$rank"
printf '%s %s %s\n' "$job" "$(hostname)" "$index" >"$root/ready.$index"
# Only a fixed list of benchmark actions can run. Each starts in a new process.
perform() {
    case "$1" in
        audit)
            if ((rank==0)); then
                bash bench/retained/report.sh
            fi
            ;;
        stress|aware)
            bash bench/timing/check.sbatch "$1" test
            ;;
        stress-report|aware-report)
            if ((rank==0));then
                bash bench/timing/check.sbatch "${1%-report}" report "$job"
            fi
            ;;
        projection|blocks|novels|compare)
            bash bench/orthogonal201/check.sbatch "$1" test
            ;;
        projection-report|blocks-report|novels-report|compare-report)
            if ((rank==0));then
                bash bench/orthogonal201/check.sbatch "${1%-report}" report "$job"
            fi
            ;;
        panel202|novels202|blocks202|review202|prepare201|screen201|validate201|report201|prepare202|screen202|validate202|report202)
            # Each generation has its own result directory. The numeric part
            # of the run ID is the actual allocation, recorded for every step.
            local gen="${1: -3}" stage="${1%???}"
            export SLURM_ARRAY_JOB_ID="$job-$gen"
            export KV_SEQUENCE="$id"
            if [[ "$stage" == prepare || "$stage" == report || "$stage" == panel || "$stage" == review ]]; then
                if ((rank == 0));then bash bench/retained/round.sh "$gen" "$stage";fi
            else
                bash bench/retained/round.sh "$gen" "$stage"
            fi
            ;;
        *) return 64 ;;
    esac
}
# Wait on the shared project filesystem. The allocation also has its own Slurm time limit.
wait_for_ranks() {
    local list
    while true; do
        list=( "$root/$1".?? )
        if ((${#list[@]} == count));then return 0;fi
        if [[ -e "$root/release" ]];then exit 0; fi
        sleep 3
    done
}
shopt -s nullglob
wait_for_ranks ready
for ((i=1; ; i++)); do
    if [[ -f "$root/001a.task" && "$i" == 2 ]]; then
        id=001a
    elif [[ -f "$root/001b.task" && "$i" == 3 ]];then
        id=001b
    elif [[ -f "$root/001b.task" && "$i" -gt 3 ]];then
        printf -v id '%03d' "$((i-2))"
    else
        printf -v id '%03d' "$i"
    fi
    while [[ ! -f "$root/$id.task" ]];do
        if [[ -e "$root/release" ]];then exit 0;fi
        sleep 3
    done
    read -r action < "$root/$id.task"
    log="logs/slurm/slurm-$job-$id-$action-rank$rank.out"
    if ((rank==0));then
        hostname
        # The batch allocation and processor rank were already verified above.
        # A controller outage must not hold rank zero behind the other workers.
        timeout 5s sinfo -a -h -o '%P %D %t' | grep "^$SLURM_JOB_PARTITION " || echo "Partition query unavailable for existing job $job in $SLURM_JOB_PARTITION" >&2
        echo "Starting $job $id $action at $(date -Iseconds)"
    fi
    status=0
    (perform "$action") >"$log" 2>&1 || status=$?
    printf '%s\n' "$status" >"$root/$id.$index.tmp"
    mv "$root/$id.$index.tmp" "$root/$id.$index"
    wait_for_ranks "$id"
    if ((rank==0));then
        result=passed
        if grep -qv '^0$' "$root/$id".?? ;then result=failed;fi
        printf '%s %s %s\n' "$action" "$result" "$(date -Iseconds)" >"$root/$id.done.tmp"
        mv "$root/$id.done.tmp" "$root/$id.done"
        cat "$root/$id.done"
    fi
done
