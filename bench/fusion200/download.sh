#!/bin/bash
set -eo pipefail
dir="${KV_WORK:-/work/$USER/edgeai-kv}/fusion200"
mkdir -p "$dir"
dest="$dir/quality-train.parquet"
digest=18609d4ef874d3ae041cf7ef6a69b64819e45c01ccc8993d5896500c46c81a5f
if [[ ! -f "$dest" ]];then
    curl -q -fsSL --connect-timeout 10 --retry 2 --max-time 90 'https://huggingface.co/datasets/tasksource/QuALITY/resolve/4892b065e6a40f44fa61bc406df4c35fe91e9290/data/train-00000-of-00001-521801e17efc9b70.parquet' -o "$dest.part"
    echo "$digest  $dest.part"|sha256sum -c -
    mv -n "$dest.part" "$dest"
fi
echo "$digest  $dest"|sha256sum -c -

