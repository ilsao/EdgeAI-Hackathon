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
from dispatch import POOL
task = read(Path(sys.argv[1]))
phase = sys.argv[2]
name=task["names"][task["part"]]
assert name.isidentifier() and task["parts"] == len(task["names"])
TMP = TMP / task["tag"]
TMP.mkdir(exist_ok=True)
directory = FILES / name
locks = task["locks"][name]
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

    if kind=="constant":
        prefix=torch.full((1,n),encode(" paper")[0],dtype=torch.long,device="cuda")
        return torch.cat([prefix,prefix.new_tensor([encode("\n\nWhat was repeated?")])],dim=1)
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
    if kind=="short":
        ask="What is the station number on Day 0? Give just the single number, no explanation."
    tail = encode("\n\n" + ask + right)
    width = n - len(start) - (len(tail) if kind in ("prompt","short") else 0)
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
        fields=len(packet),path=packet[0] if isinstance(packet[0],str) else 'dense',
    )


def decode_case(model, tok, obj, ids, n, file, result, kind, limit):
    assert file.stat().st_size == result["size"]
    t = now()
    with file.open("rb") as f:
        packet = torch.load(f, weights_only=True, map_location="cpu")
    a = now()
    layers = obj.decompress(packet)
    b = now()
    if task.get("check_remap",False):
        # This is an extra robustness check outside the timed CPU-load path.
        # Keep only the CPU reference while applying the second reconstruction.
        expected=[tuple(t.cpu() for t in row) for row in layers]
        del layers
        remapped=torch.load(file,weights_only=True,map_location="cuda")
        layers=obj.decompress(remapped)
        assert len(layers)==len(expected)
        assert all(torch.equal(t.cpu().view(torch.uint8),ref.view(torch.uint8))
                   for pair,base in zip(layers,expected,strict=True)
                   for t,ref in zip(pair,base,strict=True))
        del expected,remapped
        result["remap_identical"]=True
    assert len(layers) == 36
    for k, v, m in layers:
        assert (
            k.shape == v.shape == (1, 8, n, 128)
            and k.dtype == v.dtype == torch.bfloat16
        )
        assert m.shape == (1, 8, n) and m.dtype == torch.bool and m.any(-1).all()
        assert k.isfinite().all() and v.isfinite().all()
    if kind in ("prompt","short"):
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
    def checked(t):
        if isinstance(t,torch.Tensor):
            assert t.untyped_storage().data_ptr() not in roots
        if isinstance(t,(list,tuple,dict)):
            for child in (t.values() if isinstance(t,dict) else t):checked(child)
    checked(vars(obj))
    for x in [*vars(obj).values(), *obj.params.values()]:
        if isinstance(x, torch.Tensor):
            assert x.untyped_storage().data_ptr() not in roots


check()
duration = now() - start
if phase == "encode":
    save(TMP / "init.json", duration)
cases = []
with torch.inference_mode():
    for n, kind, limit in task.get("cases", [
        (4096, "delayed", 32),
        (8193, "delayed", 32),
        (16384, "random", 32),
        (16384, "delayed", 512),
        (16384, "prompt", 512),
    ]):
        ids = test_input(tok, n, kind)
        assert ids.size(1) == n if kind in ("prompt","short") else ids.size(1) > n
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
        POOL / "results" / task["tag"] / f"{name}-stress.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],array=os.environ["SLURM_ARRAY_JOB_ID"],source=sha(Path(__file__)),host=os.uname().nodename,
            name=name,
            locks=locks,
            device=torch.cuda.get_device_name(),
            load_plus_init=[read(TMP / "init.json"), duration],
            cases=cases,
        ),
    )
