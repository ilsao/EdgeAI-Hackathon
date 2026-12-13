#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
target=${KV_WORK:-/work/$USER/edgeai-kv}/oj-proxy-v1/source
mkdir -p "$target"
while read -r name sha url; do
    file="$target/$name.parquet"
    if [[ ! -f "$file" ]]; then
        curl -qfsSL --retry 2 --max-time 230 "https://huggingface.co/datasets/$url" -o "$file.part"
        echo "$sha  $file.part" | sha256sum -c -
        mv "$file.part" "$file"
    fi
    echo "$sha  $file" | sha256sum -c -
done < sources.tsv
