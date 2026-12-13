#!/bin/bash
set -eo pipefail
export SLURM_ARRAY_JOB_ID="$SLURM_JOB_ID"
export SLURM_ARRAY_TASK_COUNT=16
export SLURM_ARRAY_TASK_ID="$SLURM_PROCID"
if [[ "$1" == eval ]];then
    bash bench/fusion200/eval.sbatch both
    # Optional subsequent development steps in this same Slurm allocation.
    # The fixed evaluation has already terminated in separate processes.
    if [[ -f "bench/retained/runs/$SLURM_JOB_ID/enabled" ]]; then
        bash bench/retained/worker.sh
    fi
    exit 0
fi
exec bash bench/fusion200/check.sbatch "$@"

