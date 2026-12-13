"""Isolated single-submission boundary and 512-step timing checks."""

import ast
import importlib.util
import os
import sys
import time
from pathlib import Path

import torch
from common import load_model, prefill, tokenizer
from config import FILES, read, save, sha
from continuation import complete_batched

HERE = Path(__file__).resolve().parent
TMP = Path(os.environ["SCRATCH_EVAL"])
phase, name = sys.argv[1:]
directory = FILES / name
locks = read(HERE / f"{name}.json")
for file, bound in (("compress.py", 2**20), ("assets.pt", 100 * 2**20)):
    assert (
        sha(directory / file) == locks[file]
        and (directory / file).stat().st_size <= bound
    )
path = directory / "compress.py"
for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
    if isinstance(node, ast.Import):
        assert all(x.name in ("torch", "numpy", "zlib", "io") for x in node.names)
    if isinstance(node, ast.ImportFrom):
        assert not node.level and node.module in (
            "contextlib",
            "pathlib",
            "transformers",
        )
    if isinstance(node, ast.Name):
        assert node.id not in ("__import__", "eval", "exec")
spec = importlib.util.spec_from_file_location("submission", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
torch.cuda.set_per_process_memory_fraction(
    min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
)


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def test_input(tok, n, kind):
    # Same 16K, 512-token table task as bench/timing/profile_kv.py, shard 0.
    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    if kind == "random":
        prefix = torch.randint(
            0, 150000, (1, n), generator=torch.Generator().manual_seed(135)
        ).cuda()
        return torch.cat(
            [
                prefix,
                torch.tensor([encode("\nSummarize in one sentence.")], device="cuda"),
            ],
            dim=1,
        )
    left, right = tok.apply_chat_template(
        [{"role": "user", "content": "CONTENT"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split("CONTENT")
    lines = []
    for i in range(1600):
        station = i * 131 % 1009
        count = (station * 53 + 19) % 309
        lines.append(
            f"Day {i} | Station {station} | Received {count} | Shipped {count // 2} | Stored {count - count // 2}\n"
        )
    start = encode(left)
    ask = "List the first 100 days as a markdown table. Include all numeric fields and one complete row per day."
    tail = encode("\n\n" + ask + right)
    width = n - len(start) - (len(tail) if kind == "prompt" else 0)
    return torch.tensor([start + encode("".join(lines))[:width] + tail], device="cuda")


def encode_case(model, obj, ids, n, file):
    prefix = ids[:, :n].clone()
    t = now()
    _, kv, q = prefill(model, prefix, obj.query_window)
    a = now()
    packet = obj.compress(kv, q, {"input_ids": prefix, "context_length": n})
    b = now()
    with file.open("wb") as f:
        torch.save(packet, f)
    end = now()
    size = file.stat().st_size
    assert 0 < size <= n * 147456 * 2
    return dict(
        raw=n * 147456,
        size=size,
        ratio=n * 147456 / size,
        pre=a - t,
        compress=b - a,
        dump=end - b,
        peak=torch.cuda.max_memory_allocated(),
        recoded=len(packet) == 3,
    )


def decode_case(model, tok, obj, ids, n, file, result, kind, limit):
    assert file.stat().st_size == result["size"]
    t = now()
    with file.open("rb") as f:
        packet = torch.load(f, weights_only=True, map_location="cpu")
    a = now()
    layers = obj.decompress(packet)
    b = now()
    assert len(layers) == 36
    for k, v, m in layers:
        assert (
            k.shape == v.shape == (1, 8, n, 128)
            and k.dtype == v.dtype == torch.bfloat16
        )
        assert m.shape == (1, 8, n) and m.dtype == torch.bool and m.all()
        assert k.isfinite().all() and v.isfinite().all()
    if kind == "prompt":
        layers = [tuple(x[:, :, :-1] for x in layer) for layer in layers]
        n -= 1
    steps = []
    with model.register_forward_hook(lambda *args: steps.append(1)):
        c = now()
        complete_batched(model, tok, layers, ids, n, limit)
        end = now()
    result.update(
        load=a - t,
        restore=b - a,
        decode=end - c,
        steps=len(steps),
        peak=max(result["peak"], torch.cuda.max_memory_allocated()),
    )
    result["total"] = sum(
        result[k] for k in ("pre", "compress", "dump", "load", "restore", "decode")
    )
    return result


start = now()
model, tok = load_model(), tokenizer()
stamp = [p._version for p in model.parameters()]
obj = (
    module.KVCompressor(model, tok)
    if phase == "encode"
    else module.KVCompressor(None, None)
)
roots = {w.untyped_storage().data_ptr() for w in model.parameters()}


def check():
    assert stamp == [p._version for p in model.parameters()]
    assert all(not (m._forward_hooks or m._forward_pre_hooks) for m in model.modules())
    assert not hasattr(obj, "_ids")
    for x in [*vars(obj).values(), *obj.params.values()]:
        if isinstance(x, torch.Tensor):
            assert x.untyped_storage().data_ptr() not in roots


check()
duration = now() - start
if phase == "encode":
    save(TMP / "init.json", duration)
cases = []
with torch.inference_mode():
    for n, kind, limit in [
        (4096, "delayed", 32),
        (8193, "delayed", 32),
        (16384, "random", 32),
        (16384, "delayed", 512),
        (16384, "prompt", 512),
    ]:
        ids = test_input(tok, n, kind)
        assert ids.size(1) == n if kind == "prompt" else ids.size(1) > n
        file = TMP / f"{n}-{kind}.pt"
        meta = file.with_suffix(".json")
        torch.cuda.reset_peak_memory_stats()
        if phase == "encode":
            result = encode_case(model, obj, ids, n, file)
            result.update(n=n, kind=kind, limit=limit)
            save(meta, result)
        else:
            result = decode_case(model, tok, obj, ids, n, file, read(meta), kind, limit)
            cases.append(result)
        check()
        print(result)
if phase == "decode":
    save(
        HERE / "results" / f"{name}-stress.json",
        dict(
            job=os.environ["SLURM_ARRAY_JOB_ID"],
            name=name,
            locks=locks,
            device=torch.cuda.get_device_name(),
            load_plus_init=[read(TMP / "init.json"), duration],
            cases=cases,
        ),
    )
