"""Reuse an audited, hash-matched BF16 score from the same pinned split.

The encoder remains a fresh, independent process. Only the duplicate uncompressed
baseline generation is skipped. Read baseline scores in grade, after generation.
"""

import hashlib
import json
import sys

import torch
from splits import configure, f, here, prepare


@torch.inference_mode()
def decode():
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = f.codec(f.submission / "compress.py", 1, None, None)
    stamp = [p._version for p in model.parameters()]
    for i, r in enumerate(f.batch()):
        meta = f.tmp / f"meta{i}"
        item = json.loads(meta.read_text())
        n = item["cut"]
        assert n == r["cut"]
        torch.cuda.reset_peak_memory_stats()
        start = f.seconds()
        with (f.tmp / f"packet{i}").open("rb") as stream:
            payload = torch.load(stream, weights_only=True, map_location="cpu")
        layers = obj.decompress(payload)
        item["restore"] = f.seconds() - start
        del payload
        assert len(layers) == 36
        for k, v, m in layers:
            assert (
                k.shape == v.shape == (1, 8, n, 128)
                and k.dtype == v.dtype == torch.bfloat16
            )
            assert m.dtype == torch.bool and m.shape == k.shape[:-1]
        suffix, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
        ids = torch.nn.functional.pad(suffix[None].cuda(), (n, 0))
        start = f.seconds()
        item["pred"] = f.complete_batched(model, tok, layers, ids, n, limit)
        item["seconds"] = item["enc"] + item["restore"] + f.seconds() - start
        item["peak"] = max(item["peak"], torch.cuda.max_memory_allocated())
        assert stamp == [p._version for p in model.parameters()] and not f.hooks(model)
        del k, v, m, layers
        meta.write_text(json.dumps(item))
        print("decoded", i, n)


def grade(split):
    refjob = {"validation": "1019603", "dev": "1019548"}[split]
    ref = json.loads((f.store / refjob / f"{f.shard}.json").read_text())
    rows = f.batch()
    labels = f.source(rows, ("answers", "all_classes"))
    for i, (r, old) in enumerate(zip(rows, ref, strict=True)):
        assert all(old[k] == r[k] for k in r)
        item = json.loads((f.tmp / f"meta{i}").read_text())
        assert all(item[k] == old[k] for k in ("cut", "size", "raw"))
        x = labels[r["id"]]
        item["pred"] = f.score(
            dict(**r, answers=x["answers"], classes=x["all_classes"]), item["pred"]
        )
        r.update(item, base=old["base"], baseline_job=refjob)
    folder = f.store / f.job
    folder.mkdir(exist_ok=True, parents=True)
    (folder / f"{f.shard}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    phase, split, profile = sys.argv[1:]
    configure(split)
    f.submission = f.ROOT / "highrate/submissions" / profile
    lock = json.loads((here.parent / profile / "freeze.json").read_text())
    assert all(
        hashlib.sha256((f.submission / k).read_bytes()).hexdigest() == v
        for k, v in lock.items()
    )
    if phase == "prepare":
        prepare(split)
    elif phase == "encode":
        f.compute(True)
    elif phase == "decode":
        decode()
    elif phase == "grade":
        grade(split)
