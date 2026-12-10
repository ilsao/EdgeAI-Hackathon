"""Measure a reversible DEFLATE wrapper on the frontier's serialized payloads."""

import io
import json
import os
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch


def measure(path):
    before = path.read_bytes()
    start = time.perf_counter()
    packed = torch.frombuffer(
        bytearray(zlib.compress(before, level=1)), dtype=torch.uint8
    )
    outer = io.BytesIO()
    torch.save(packed, outer)
    size = outer.tell()
    outer.seek(0)
    restored = torch.load(outer, map_location="cpu", weights_only=True)
    after = zlib.decompress(memoryview(restored.numpy()))
    assert before == after, path.name
    return size, time.perf_counter() - start


def main():
    folder = (
        Path(os.environ["KV_WORK"])
        / (sys.argv[1] if len(sys.argv) > 1 else "frontier")
        / os.environ["SLURM_ARRAY_TASK_ID"]
    )
    rows = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path in sorted(folder.glob("*.json")):
            meta = json.loads(path.read_text())
            if "variants" not in meta:
                continue
            names = [name for name in meta["variants"] if name != "B05"]
            files = [folder / f"{path.stem}{name}.pt" for name in names]
            rows[path.stem] = dict(zip(names, pool.map(measure, files), strict=True))
    if not rows:
        raise ValueError("No encoded frontier examples found")
    (folder / "lossless.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
