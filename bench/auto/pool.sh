#!/bin/bash
set -eo pipefail
umask 077
source "$HOME/.bashrc"
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 KV_PROFILE=blend
export PYTORCH_ALLOC_CONF=expandable_segments:True
export SCRATCH_EVAL=$(mktemp -d "${TMPDIR:-/tmp}/autokv.XXXXXXXX")
export TMPDIR="$SCRATCH_EVAL"
export OMP_NUM_THREADS=4
export PYTHONPATH="$PWD/bench/latent203:$PWD/bench/fusion200:$PWD/bench/tangent199:$PWD/bench/refine198:$PWD/bench/spectrum197:$PWD/bench/key196:$PWD/bench/replay195:$PWD/bench/detail194:$PWD/bench/factor193:$PWD/bench/sentry192:$PWD/bench/guard191:$PWD/bench/focus188:$PWD/bench/pool185:$PWD/bench/redistribute185:$PWD/bench/lift185:$PWD/bench/fit176:$PWD/bench/response175:$PWD/bench:$PWD/bench/fixed:$PWD/bench/distill:$PWD/bench/ruler:$KV_WORK/ruler/packages"
py="$KV_WORK/env/bin/python"
echo "Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Allocation $SLURM_JOB_ID on $(hostname), $SLURM_PROCID, $1"
time0=$(date +%s)
finish_pool(){
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; wait "$pid" || true; fi
    rm -r -- "$SCRATCH_EVAL"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Total Cost: $(($(date +%s)-time0)) s"
}
trap finish_pool EXIT
if [[ "$1" == buildpool ]];then
    "$py" -u bench/auto/plan.py
    "$py" -u bench/auto/tests.py
    exit
fi
[[ "$1" == startpool && "$SLURM_NTASKS" == 16 ]]
if [[ "$SLURM_PROCID" == 0 ]]; then
    "$py" -u bench/auto/coord.py &
    pid=$!
fi
"$py" -u bench/auto/worker.py
if [[ -n "$pid" ]];then wait "$pid"; pid=; fi

