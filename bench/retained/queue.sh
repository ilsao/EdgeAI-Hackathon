#!/bin/bash
# An atomic, owner-only handoff from the submission node to a running batch allocation.
set -euo pipefail
umask 077
job=${1:?job}
name=${2:?task}
[[ "$job" =~ ^[0-9]+$ ]]
experiment=
case "$name" in
    repair204) experiment=repair204; name=blocks202 ;;
    merge204) experiment=merge204; name=review202 ;;
    auditpool|upgradepool) experiment="$name"; name=report202 ;;
    seedpool) experiment=seedpool; name=report202 ;;
    buildpool) experiment=buildpool; name=report202 ;;
    startpool) experiment=startpool; name=screen202 ;;
    recheck202) experiment=recheck202; name=report202 ;;
    screen204|panel204|novels204|blocks204|review204|prepare204|validate204|report204)
        experiment=adapt204
        name="${name%???}202" ;;
    screen203|panel203|novels203|blocks203|review203|prepare203|validate203|report203)
        # The retained workers use the 202 stage names as their execution slots.
        # Keep a separate manifest and output directory per experiment.
        experiment=latent203
        name="${name%???}202" ;;
esac
case "$name" in
    audit|stress|stress-report|aware|aware-report|projection|projection-report|blocks|blocks-report|novels|novels-report|compare|compare-report|panel202|novels202|blocks202|review202|prepare201|screen201|validate201|report201|prepare202|screen202|validate202|report202|release) ;;
    *) exit 64 ;;
esac
root="bench/retained/runs/$job"
[[ -O "$root" && -f "$root/enabled" && ! -e "$root/release" ]]
[[ "$(timeout 12s squeue -a -h -j "$job" -u "$USER" -o %T)" == RUNNING ]]
if [[ "$name" == release ]];then
    touch "$root/release"
    exit 0
fi
shopt -s nullglob
queue=("$root"/[0-9][0-9][0-9].task)
printf -v id '%03d' "$((${#queue[@]}+1))"
tmp=$(mktemp "$root/pending.XXXXXX")
printf '%s\n' "$name" >"$tmp"
if [[ -n "$experiment" ]]; then
    printf '%s\n' "$experiment" >"$root/$id.experiment"
fi
ln "$tmp" "$root/$id.task"
unlink "$tmp"
echo "$job step $id $name${experiment:+ ($experiment)} logs/slurm/slurm-$job-$id-$name-rank%t.out" |tee -a "$root/steps.txt"
