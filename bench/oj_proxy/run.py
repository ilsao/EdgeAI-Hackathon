"""Paired BF16 and five locked submissions. Labels are opened only by grade."""

import hashlib
import importlib.util
import os
from pathlib import Path
import struct
import sys
import time

from config import DATA, FILES, HERE, NAMES, locks, read, save, sha
from metrics import agreement, per_answer

phase, split, mode = sys.argv[1:]
assert split in ("dev", "replication", "blind") and mode in ("prompt", "delayed")
job = os.environ["SLURM_ARRAY_JOB_ID"]
rank = int(os.environ["SLURM_ARRAY_TASK_ID"])
scratch = Path(os.environ["SCRATCH_EVAL"])
root = DATA / split
manifest = HERE / "results/manifest.json"
audit = read(manifest)
assert locks() == audit["submission"]
assert sha(root / "plan.json") == audit["splits"][split]["sha"]
rows = [r for r in read(root / "plan.json") if r["rank"] == rank]
sources = {
    p: sha(HERE / p)
    for p in (
        "run.py",
        "config.py",
        "metrics.py",
        "../common.py",
        "../distill/continuation.py",
    )
}
meta = dict(
    job=job, rank=rank, split=split, mode=mode, manifest=sha(manifest), sources=sources
)
if phase == "encode":
    save(scratch / "meta.json", meta)
else:
    assert read(scratch / "meta.json") == meta


def grade():
    scores = []
    for r in rows:
        refs = root / (r["id"] + ".refs")
        assert sha(refs) == r["refs"]
        gold = read(refs)
        result = read(scratch / (r["id"] + ".json"))
        base = result["bf16"]
        versions = {
            k: {**per_answer(result[k], gold), "agreement": agreement(result[k], base)}
            for k in NAMES
        }
        scores.append(
            dict(
                id=r["id"],
                kind=r["kind"],
                bin=r["bin"],
                mode=mode,
                bf16=per_answer(base, gold),
                versions=versions,
                cost=result["cost"],
            )
        )
    save(DATA / "runs" / job / f"{rank}.json", dict(**meta, rows=scores))
    print("graded", job, rank, len(scores))


def clean(model):
    assert all(not (m._forward_hooks or m._forward_pre_hooks) for m in model.modules())
    return [w._version for w in model.parameters()]


def load_codec(name, model, tok):
    spec = importlib.util.spec_from_file_location(
        "submission_" + name, FILES / name / "compress.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    obj = mod.KVCompressor(model, tok)
    assert obj.query_window == 32
    return obj


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def tokens(r, prefix):
    n = r["cut"] if prefix else r["n"]
    with (root / (r["id"] + ".ids")).open("rb") as stream:
        binary = stream.read(4 * n)
    assert hashlib.sha256(binary).hexdigest() == r["prefix" if prefix else "sha"]
    return torch.tensor(struct.unpack(f"<{n}I", binary), device="cuda")[None]


def complete(model, tok, r, layers, n):
    if mode == "prompt":
        layers = [tuple(x[:, :, :-1] for x in layer) for layer in layers]
        n -= 1
    return complete_batched(model, tok, layers, tokens(r, False), n, r["limit"])


def visible(layers, n):
    assert len(layers) == 36
    masks = []
    for part in layers:
        assert len(part) in (2, 3)
        k, v = part[:2]
        assert (
            k.shape == v.shape == (1, 8, n, 128)
            and k.dtype == v.dtype == torch.bfloat16
        )
        if len(part) == 3:
            m = part[2]
            assert m.shape == (1, 8, n) and m.dtype == torch.bool
            masks.append(m.sum())
    return (36 - len(masks)) * 8 * n + (int(torch.stack(masks).sum()) if masks else 0)


def encode(model, tok, objects, r, n, order, stamp):
    ids = tokens(r, mode == "delayed")
    torch.cuda.reset_peak_memory_stats()
    t = clock()
    _, kv, q = prefill(model, ids, 32)
    pre = clock() - t
    peak = torch.cuda.max_memory_allocated()
    raw = sum(x.nbytes for part in kv for x in part)
    assert raw == 147456 * n and len(q) == 36
    cost = {}
    for name in order:
        torch.cuda.reset_peak_memory_stats()
        path = scratch / (r["id"] + name + ".pt")
        start = clock()
        blob = objects[name].compress(kv, q, {"input_ids": ids, "context_length": n})
        a = clock()
        with path.open("wb") as f:
            torch.save(blob, f)
        b = clock()
        del blob
        size = path.stat().st_size
        assert 0 < size <= 2 * raw and clean(model) == stamp
        cost[name] = dict(
            n=n,
            raw=raw,
            size=size,
            pre=pre,
            compress=a - start,
            dump=b - a,
            encode_peak=max(peak, torch.cuda.max_memory_allocated()),
        )
    del q
    return dict(cost=cost, bf16=complete(model, tok, r, kv, n))


def decode(model, tok, objects, r, n, order, stamp):
    result = read(scratch / (r["id"] + ".json"))
    for name in order:
        torch.cuda.reset_peak_memory_stats()
        path = scratch / (r["id"] + name + ".pt")
        cost = result["cost"][name]
        assert cost["size"] == path.stat().st_size and cost["n"] == n
        start = clock()
        with path.open("rb") as f:
            blob = torch.load(f, map_location="cpu", weights_only=True)
        a = clock()
        layers = objects[name].decompress(blob)
        b = clock()
        del blob
        count = visible(layers, n)
        c = clock()
        result[name] = complete(model, tok, r, layers, n)
        cost.update(
            load=a - start,
            restore=b - a,
            decode=clock() - c,
            visible=count,
            decode_peak=torch.cuda.max_memory_allocated(),
        )
        del layers
        assert clean(model) == stamp
    return result


def compute():
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    model, tok = load_model(), tokenizer()
    stamp = clean(model)
    objects = {name: load_codec(name, model, tok) for name in NAMES}
    assert clean(model) == stamp
    task = encode if phase == "encode" else decode
    with torch.inference_mode():
        for i, r in enumerate(rows):
            idx = (i + rank) % len(NAMES)
            n = r["cut" if mode == "delayed" else "n"]
            t = clock()
            result = task(model, tok, objects, r, n, NAMES[idx:] + NAMES[:idx], stamp)
            save(scratch / (r["id"] + ".json"), result)
            print(phase, i + 1, len(rows), n, round(clock() - t, 3))


if phase == "grade":
    grade()
else:
    import torch
    from common import load_model, prefill, tokenizer
    from continuation import complete_batched

    compute()
