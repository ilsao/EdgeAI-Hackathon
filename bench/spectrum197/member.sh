#!/bin/bash
set -eo pipefail
export SLURM_ARRAY_JOB_ID="$SLURM_JOB_ID"
export SLURM_ARRAY_TASK_COUNT=16
export SLURM_ARRAY_TASK_ID="$SLURM_PROCID"
if [[ "$1" == eval ]];then exec bash bench/spectrum197/eval.sbatch both; fi
exec bash bench/spectrum197/check.sbatch "$@"
