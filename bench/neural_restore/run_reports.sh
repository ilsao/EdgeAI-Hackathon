#!/bin/bash
# Historical job IDs for this study. Use new IDs when reproducing on another cluster.
set -eu
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
py="$KV_WORK/env/bin/python"
dir=bench/neural_restore
arms=(plus3_fast k10-b3-r0 k10-b3-r16 k10-b3-r4)
b=(1014744 1014779 1014883 1014888)
c=(1014749 1014783)
"$py" "$dir/report.py" pilot 1014588 1014605 1014646
"$py" "$dir/report.py" refine 1014588 1014605 1014646 1014665
"$py" "$dir/report.py" development 1014588 1014605 1014646 1014665 1014666 1014715 --ids development.json --arms "${arms[@]}"
"$py" "$dir/report.py" development_extension 1014666 1014715 --ids remaining.json --arms "${arms[@]}"
"$py" "$dir/report.py" B "${b[@]}" --ids B.json --arms "${arms[@]}"
"$py" "$dir/report.py" C "${c[@]}" --ids C.json --arms "${arms[@]}"
"$py" "$dir/report.py" validation "${b[@]}" "${c[@]}" --ids validation.json --arms "${arms[@]}"
"$py" "$dir/audit.py"
"$py" "$dir/ledger.py" 1014575 1014588 1014605 1014638 1014646 1014665 1014666 1014689 1014715 1014744 1014749 1014779 1014783 1014852 1014883 1014888
cp "$KV_WORK/neural_restore/verification.json" "$KV_WORK/neural_restore/lossless.json" "$dir/results/"
"$py" "$dir/decision.py"
