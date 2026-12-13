#!/bin/bash
set -eo pipefail
dir=bench/residual202
export KV_WORK=${KV_WORK:-/work/$USER/edgeai-kv}
export PYTHONDONTWRITEBYTECODE=1
py="$KV_WORK/env/bin/python"
test ! -e "$dir/locked.json"
"$py" "$dir/publish.py"
"$py" "$dir/make.py" residual202
/work/$USER/edgeai-kv/uv-cache/archive-v0/lmR6oL3KjgmbwysZ/bin/ruff format highrate/submissions/residual202/compress.py
"$py" "$dir/make.py" residual202 lock
bash "$dir/check.sbatch" verify residual202
bash "$dir/check.sbatch" parity
bash "$dir/check.sbatch" balance
bash "$dir/check.sbatch" seal

