#!/bin/bash
set -eo pipefail
export KV_WORK="/work/$USER/edgeai-kv" PYTHONDONTWRITEBYTECODE=1
py="$KV_WORK/env/bin/python"
root="$KV_WORK/auto-v1"
echo "Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
begin=$(date +%s)
"$py" -B bench/auto/tests.py
"$py" -B bench/auto/integration.py
"$py" -B bench/auto/rankings.py
if [[ "$1" == upgrade ]];then
    for task in a:redistribute b:shrink c:tails;do
        kind=${task%:*}
        arm=${task#*:}
        "$py" -B bench/auto/submit.py "bench/auto/agents/$kind" "smoke207_$kind" confirm --preflight "$arm"
    done
    if [[ -f "$root/drain" ]];then mv "$root/drain" "$root/drained-$SLURM_JOB_ID-$KV_SEQUENCE";fi
fi
echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Total Cost: $(($(date +%s)-begin)) s"
