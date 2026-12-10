#!/bin/bash
set -euo pipefail
root=${KV_WORK:-/work/$USER/edgeai-kv}
model_rev=b968826d9c46dd6066d109eabc6255188de91218
dataset_rev=5e628be450b7e67fb7ae6e201bd6d8f7056f7672
official_rev=2e00731f8d0bff23dc4325161044d0ed8af94c1e
mkdir -p "$root/model"
export UV_CACHE_DIR="$root/uv-cache"
test -x "$root/env/bin/python" || uv venv --python 3.13 "$root/env"
uv pip install --python "$root/env/bin/python" torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$root/env/bin/python" transformers==4.57.6 accelerate jieba rouge rapidfuzz fuzzywuzzy
if [[ ! -d "$root/LongBench/.git" ]]; then
    git clone https://github.com/THUDM/LongBench "$root/LongBench"
fi
git -C "$root/LongBench" checkout --detach "$official_rev"
curl -fLsS --retry 3 "https://huggingface.co/datasets/THUDM/LongBench/resolve/$dataset_rev/data.zip" -o "$root/data.zip"
unzip -oq "$root/data.zip" -d "$root"
"$root/env/bin/python" - "$root/model" "$model_rev" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-8B", revision=sys.argv[2], local_dir=sys.argv[1],
                  allow_patterns=["*.json","*.safetensors","*.txt","*.jinja"])
PY
