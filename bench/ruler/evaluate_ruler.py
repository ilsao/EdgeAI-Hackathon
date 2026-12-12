"""Independent encode, decode and grade processes, without prediction logs."""

import json
import os
import re
import struct
import sys
from pathlib import Path

import torch
from protocol import HERE, LOCK, REV, STORE, SUBMISSION, parquet, sha, verify_codec

sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "distill"))
sys.path.insert(0, str(SUBMISSION))
from common import load_model, prefill, tokenizer
from continuation import complete_batched
from evaluate import seconds

from compress import KVCompressor

SCRATCH = Path(os.environ["SCRATCH_EVAL"])
SHARD = int(os.environ["SLURM_ARRAY_TASK_ID"])
JOB = os.environ["SLURM_ARRAY_JOB_ID"]


def load_ids(folder, row, part):
    data = (folder / f"{row['id']}.{part}").read_bytes()
    assert sha(data) == row[part + "_sha256"]
    length = row["cut"] if part == "prefix" else row["length"] - row["cut"]
    return torch.tensor(struct.unpack(f"<{length}I", data), device="cuda")[None]


def clean(model):
    assert all(not (m._forward_hooks or m._forward_pre_hooks) for m in model.modules())
    return [w._version for w in model.parameters()]


@torch.inference_mode()
def compute(folder, rows, encode):
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = load_model(), tokenizer()
    stamp = clean(model)
    obj = KVCompressor(model, tok) if encode else KVCompressor(None, None)
    assert stamp == clean(model)
    for row in rows:
        rid = row["id"]
        n = row["cut"]
        assert 4096 <= n < row["length"] <= 16384
        packet, metadata = SCRATCH / rid, SCRATCH / f"{rid}.json"
        torch.cuda.reset_peak_memory_stats()
        if encode:
            ids = load_ids(folder, row, "prefix")
            start = seconds()
            _, kv, q = prefill(model, ids, obj.query_window)
            blob = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
            with packet.open("wb") as f:
                torch.save(blob, f)
            item = {
                "enc": seconds() - start,
                "raw": sum(x.nbytes for pair in kv for x in pair),
                "size": packet.stat().st_size,
                "peak": torch.cuda.max_memory_allocated(),
            }
            assert (
                item["raw"] == 36 * 2 * 8 * n * 128 * 2
                and 0 < item["size"] <= 2 * item["raw"]
            )
            del blob, kv, q, ids
        else:
            item = json.loads(metadata.read_text())
            start = seconds()
            with packet.open("rb") as f:
                blob = torch.load(f, map_location="cpu", weights_only=True)
            layers = obj.decompress(blob)
            item["restore"] = seconds() - start
            assert len(layers) == 36
            for k, v, m in layers:
                assert (
                    k.shape == v.shape == (1, 8, k.size(2), 128) and 0 < k.size(2) <= n
                )
                assert k.dtype == v.dtype == torch.bfloat16
                assert m.shape == k.shape[:-1] and m.dtype == torch.bool
            del blob, k, v, m
            assert stamp == clean(model)
            # The continuation helper reads only ids[:, n:]. Leave the prefix
            # unavailable until compressed generation is complete.
            suffix = load_ids(folder, row, "suffix")
            ids = torch.nn.functional.pad(suffix, (n, 0))
            start = seconds()
            item["pred"] = complete_batched(model, tok, layers, ids, n, row["limit"])
            item["decode"] = seconds() - start
            item["seconds"] = item["enc"] + item["restore"] + item["decode"]
            item["peak"] = max(item["peak"], torch.cuda.max_memory_allocated())
            del layers
            assert stamp == clean(model)
            prefix = load_ids(folder, row, "prefix")
            _, full, queries = prefill(model, prefix, obj.query_window)
            del prefix, queries
            item["base"] = complete_batched(model, tok, full, ids, n, row["limit"])
            del full, ids, suffix
        assert stamp == clean(model)
        metadata.write_text(json.dumps(item))
        print("encoded" if encode else "decoded", rid, n, flush=True)


def metric(task, prediction, refs):
    cleaned = re.sub(r"[\x00-\x1f]", "", prediction.strip()).strip().lower()
    assert refs and all(isinstance(s, str) and s.strip() for s in refs)
    found = [float(s.lower() in cleaned) for s in refs]
    return max(found) if task.startswith("qa_") else sum(found) / len(found)


def grade(rows, digest):
    sys.path.insert(0, str(STORE / "packages"))
    import pyarrow.parquet as pq

    # All paired predictions in this shard must exist before any reference read.
    outcomes = [json.loads((SCRATCH / f"{r['id']}.json").read_text()) for r in rows]
    assert all("base" in item and "pred" in item for item in outcomes)
    tables = {
        b: pq.read_table(parquet(b), columns=["task", "answer"])
        for b in {r["bucket"] for r in rows}
    }
    for row, item in zip(rows, outcomes, strict=True):
        ref = tables[row["bucket"]].slice(row["index"], 1).to_pylist()[0]
        assert row["task"] == ref["task"]
        for field in ("base", "pred"):
            item[field] = metric(row["task"], item[field], ref["answer"])
        item["id"] = row["id"]
    path = STORE / JOB
    path.mkdir(exist_ok=True)
    with (path / f"{SHARD}.json").open("x") as f:
        json.dump({"plan_sha256": digest, "rows": outcomes}, f)
    print("graded", len(outcomes), digest)


def main():
    phase, plan = sys.argv[1:]
    verify_codec()
    assert (
        Path(sys.modules[KVCompressor.__module__].__file__).resolve()
        == SUBMISSION / "compress.py"
    )
    folder = STORE / plan
    data = (folder / "plan.json").read_bytes()
    assert data == (HERE / "results/plan.json").read_bytes()
    manifest = json.loads(data)
    assert manifest["lock"] == LOCK and manifest["revision"] == REV
    if os.environ.get("RULER_CHANGED") == "1":
        from merge import subset

        rows = subset(manifest["rows"], SHARD)
    else:
        rows = [row for row in manifest["rows"] if row["shard"] == SHARD]
        assert len(rows) == 8
    if phase == "grade":
        grade(rows, sha(data))
    else:
        assert phase in ("encode", "decode")
        compute(folder, rows, phase == "encode")


if __name__ == "__main__":
    main()
