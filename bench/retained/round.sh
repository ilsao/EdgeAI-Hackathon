#!/bin/bash
set -eo pipefail
case "$1" in
    201) dir=bench/orthogonal201 ;;
    202) dir=bench/residual202 ;;
    *) exit 64 ;;
esac
manifest="bench/retained/runs/$SLURM_JOB_ID/$KV_SEQUENCE.experiment"
if [[ -f "$manifest" ]];then
    [[ -O "$manifest" && "$1" == 202 ]]
    experiment=$(cat "$manifest")
    case "$experiment" in
        repair204|merge204)
            export SLURM_ARRAY_JOB_ID="$SLURM_JOB_ID-204"
            if [[ "$experiment" == repair204 ]];then
                exec bash bench/adapt204/check.sbatch repair test
            fi
            for name in repair novels blocks compare;do
                bash bench/adapt204/check.sbatch "$name" report "$SLURM_ARRAY_JOB_ID"
            done
            exit 0 ;;
        auditpool|upgradepool) exec bash bench/auto/audit.sh "${experiment%pool}" ;;
        seedpool) exec bash bench/auto/seed.sh ;;
        buildpool|startpool)
            exec bash bench/auto/pool.sh "$experiment"
            ;;
        recheck202)
            [[ "$2" == report ]]
            work=${KV_WORK:-/work/$USER/edgeai-kv}
            export KV_WORK="$work" SCRATCH_EVAL="${TMPDIR:-/tmp}"
            export PYTHONPATH="$PWD/bench/fusion200:$PWD/bench/tangent199:$PWD/bench/refine198:$PWD/bench/spectrum197:$PWD/bench/key196:$PWD/bench/replay195:$PWD/bench/detail194:$PWD/bench/factor193:$PWD/bench/sentry192:$PWD/bench/guard191:$PWD/bench/focus188:$PWD/bench/pool185:$PWD/bench/redistribute185:$PWD/bench/lift185:$PWD/bench/fit176:$PWD/bench/response175:$PWD/bench:$PWD/bench/fixed:$PWD/bench/distill:$PWD/bench/ruler:$KV_WORK/ruler/packages"
            exec "$work/env/bin/python" -B bench/retained/recheck.py
            ;;
        latent203|adapt204) dir="bench/$experiment" ;;
        *) exit 64 ;;
    esac
    export SLURM_ARRAY_JOB_ID="$SLURM_JOB_ID-${experiment: -3}"
fi
echo "Allocation $SLURM_JOB_ID sequence $KV_SEQUENCE stage $2 group $SLURM_ARRAY_JOB_ID"
case "$2" in
    screen|novels|blocks) bash "$dir/check.sbatch" "$2" test ;;
    panel) bash "$dir/check.sbatch" screen report "$SLURM_ARRAY_JOB_ID" ;;
    review)
        for name in novels blocks compare; do
            bash "$dir/check.sbatch" "$name" report "$SLURM_ARRAY_JOB_ID"
        done
        if [[ -f "$manifest" ]];then
            work=${KV_WORK:-/work/$USER/edgeai-kv}
            "$work/env/bin/python" -B bench/retained/measure.py "$SLURM_JOB_ID" "$experiment" "$((10#$KV_SEQUENCE - 4))"
        fi
        ;;
    prepare) bash "$dir/prepare.sh" ;;
    validate) test -s "$dir/locked.json" && bash "$dir/eval.sbatch" both ;;
    report) bash "$dir/report.sh" ;;
    *) exit 64 ;;
esac
