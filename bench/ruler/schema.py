"""Check only schema and the portion common to every prompt in a category."""

import collections
import os
from pathlib import Path

import pyarrow.parquet as pq

root = (
    Path(os.environ["KV_WORK"]) / "ruler" / "24adceac8a0e6532936e8d721cd9e9084d2e4686"
)
common = {}
for config in (4096, 8192, 16384):
    data = pq.ParquetFile(root / f"{config}.parquet")
    print(config, data.schema.names, data.metadata.num_rows)
    counts = collections.Counter()
    for batch in data.iter_batches(
        batch_size=128, columns=["task", "context", "max_new_tokens"]
    ):
        for row in batch.to_pylist():
            task = row["task"]
            counts[task, row["max_new_tokens"]] += 1
            kind = task
            value = row["context"].strip()[:145]
            common[kind] = os.path.commonprefix([value, common.get(kind, value)])
    assert sum(counts.values()) == 6500
for k, v in common.items():
    print(k, "shared template", repr(v))
