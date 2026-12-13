#!/bin/bash
# The two evaluators ran in the same distributed Slurm step, so there is no
# need to stage or duplicate any raw shard. Use the existing hash-checked scripts.
set -eo pipefail
job="${SLURM_ARRAY_JOB_ID:?}"
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
dir=bench/residual202
if [[ ! -s "$dir/results/agnostic.json" ]];then
    bash "$dir/check.sbatch" quick_report delayed
    exit 0
fi
bash "$dir/check.sbatch" quick_report prompt
"$KV_WORK/env/bin/python" -B bench/residual202/ledger.py
bash "$dir/check.sbatch" long report "$job"
bash "$dir/check.sbatch" external report "$job"
bash "$dir/check.sbatch" audit "$job" "$job"
for entry in compare185 risk185 history paired_best compare192 transitions compare_reference criteria;do
    bash "$dir/check.sbatch" "$entry"
done
test -s "$dir/results/criteria.json"


