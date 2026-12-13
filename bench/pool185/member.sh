#!/bin/bash
set -eo pipefail
# Map one Slurm task to one of the fixed 16 dataset shards.
export SLURM_ARRAY_JOB_ID=$SLURM_JOB_ID
export SLURM_ARRAY_TASK_COUNT=16
idx=$SLURM_PROCID
if [[ "$1" == dev12 ]];then
    [[ "$SLURM_NTASKS" = 12 ]]
    if ((idx>=4));then idx=$((idx+4)); fi
    export SLURM_ARRAY_TASK_ID=$idx
    exec bash bench/pool185/job.sbatch chain output short 15
fi
[[ "$SLURM_NTASKS" = 16 ]]
export SLURM_ARRAY_TASK_ID=$idx
if [[ "$1" = eval ]];then
    exec bash bench/pool185/eval.sbatch both
else
    exec bash bench/pool185/job.sbatch "${@:2}"
fi
