#!/bin/bash
set -eu
dir="${KV_WORK:-/work/$USER/edgeai-kv}/response175"
mkdir -p "$dir"
rev=2fec9fd81f1dc971569a9b729c43f2f0e6436637
file="$dir/race-$rev.parquet"
if [ ! -f "$file" ]; then
  curl -qfsSL --retry 2 --connect-timeout 12 --max-time 100 "https://huggingface.co/datasets/ehovy/race/resolve/$rev/high/train-00000-of-00001.parquet" -o "$file.part"
  mv "$file.part" "$file"
fi
sha256sum "$file"
ls -lh "$file"
