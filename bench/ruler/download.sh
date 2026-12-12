#!/bin/bash
# Fetch only the pinned public RULER data and the parquet reader for the harness.
set -euo pipefail
work=${KV_WORK:-/work/$USER/edgeai-kv}
revision=24adceac8a0e6532936e8d721cd9e9084d2e4686
folder="$work/ruler/$revision"
mkdir -p "$folder"
if [[ ! -f "$work/ruler/packages/pyarrow/__init__.py" ]]; then
    uv pip install --python "$work/env/bin/python" --target "$work/ruler/packages" \
        --cache-dir "$work/uv-cache" --only-binary :all: --no-deps pyarrow==21.0.0
fi
while read -r len sha; do
    file="$folder/$len.parquet"
    if [[ -f "$file" ]] && echo "$sha  $file" | sha256sum -c -; then
        continue
    fi
    curl -fsSL --retry 3 --max-time 240 \
        "https://huggingface.co/datasets/simonjegou/ruler/resolve/$revision/$len/test-00000-of-00001.parquet" \
        -o "$file.part"
    echo "$sha  $file.part" | sha256sum -c -
    mv "$file.part" "$file"
done <<'DIGESTS'
4096 47951890333763a6eede43bc5dbdc9f4f028f312a312f7299db05f7485ad1444
8192 bc1a86a21e7e91aea9c0615bd2a9704661d77147efab14faf39945cb758d04fc
16384 061d1090d4fde891fa8c1fb66253c33ae50f8e68fe473a70bd162e463c240000
DIGESTS
