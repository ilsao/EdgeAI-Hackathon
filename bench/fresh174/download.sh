#!/bin/bash
set -e
dir="${KV_WORK:-/work/$USER/edgeai-kv}/fresh174"
mkdir -p "$dir"
dest="$dir/quality-4892b065e6a40f44fa61bc406df4c35fe91e9290.parquet"
if [[ ! -f "$dest" ]]; then
  curl -q -fsSL --retry 2 --connect-timeout 10 --max-time 120 'https://huggingface.co/datasets/tasksource/QuALITY/resolve/4892b065e6a40f44fa61bc406df4c35fe91e9290/data/validation-00000-of-00001-c057a0698ad4d3c4.parquet' -o "$dest.part"
  mv "$dest.part" "$dest"
fi
ls -l "$dest"; sha256sum "$dest"
echo "110ec89895d7fb0ea273d2689fc5f69b2031a837ec5c4eabf2ab098d0561655f  $dest" | sha256sum -c -
