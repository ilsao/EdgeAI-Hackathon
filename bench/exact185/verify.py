"""Two-process compliance, timing and boundary checks including a CPU-only packet."""

import ast
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "mixed"))
from experiment import f, generate
from trial176 import equal

phase, name = sys.argv[1:]
folder = f.ROOT / "highrate/submissions" / name
lock = json.loads((here / (name + ".json")).read_bytes())
assert set(lock) == {"compress.py", "assets.pt"}
for k, v in lock.items():
    assert hashlib.sha256((folder / k).read_bytes()).hexdigest() == v
assert (folder / "compress.py").stat().st_size <= 2**20 and (
    folder / "assets.pt"
).stat().st_size <= 100 * 2**20
source = (folder / "compress.py").read_text(encoding="utf-8")
for item in ast.walk(ast.parse(source)):
    if isinstance(item, ast.ImportFrom):
        assert not item.level and item.module in (
            "pathlib",
            "contextlib",
            "transformers",
        )
    elif isinstance(item, ast.Import):
        assert all(e.name in ("io", "zlib", "numpy", "torch") for e in item.names)
    elif isinstance(item, ast.Name):
        assert item.id not in ("__import__", "eval", "exec")


@torch.inference_mode()
def test():
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    stamp = [p._version for p in model.parameters()]
    obj = f.codec(
        folder / "compress.py",
        1,
        model if phase == "encode" else None,
        tok if phase == "encode" else None,
    )
    old = f.codec(
        f.ROOT / "highrate/submissions/fit176/compress.py",
        1,
        model if phase == "encode" else None,
        tok if phase == "encode" else None,
    )
    roots = {w.untyped_storage().data_ptr() for w in model.parameters()}

    def check():
        assert not f.hooks(model)
        assert stamp == [p._version for p in model.parameters()]
        assert all(
            v.untyped_storage().data_ptr() not in roots for v in obj.params.values()
        )
        assert set(vars(obj)) == {"model", "params", "tok", "groups", "fraction"}

    check()
    report = {"job": os.environ["SLURM_ARRAY_JOB_ID"], "hashes": lock, "cases": []}
    for n, pattern in [
        (4096, "flat"),
        (4096, "prose"),
        (8193, "prose"),
        (16384, "random"),
        (16384, "prose"),
        (4096, "prompt"),
        (16384, "prompt"),
    ]:
        torch.cuda.reset_peak_memory_stats()
        base = f.tmp / f"{n}-{pattern}"
        path = base.with_suffix(".pt")
        if phase == "encode":
            if pattern == "flat":
                ids = torch.full((1, n), 42, device="cuda", dtype=torch.long)
            elif pattern == "random":
                ids = torch.randint(
                    0, 150000, (1, n), generator=torch.Generator().manual_seed(1732)
                ).cuda()
            else:
                text = "".join(
                    f"Station {i} receives {i % 103} packages on route {i * 53 % 709}. Delivery time {i % 24}:30.\n"
                    for i in range(2000)
                )
                ids = tok.encode(text, add_special_tokens=False, return_tensors="pt")[
                    :, :n
                ].cuda()
                if pattern == "prompt":
                    left, right = tok.apply_chat_template(
                        [{"role": "user", "content": "TEXT"}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    ).split("TEXT")
                    lead = tok.encode(
                        left, add_special_tokens=False, return_tensors="pt"
                    ).cuda()
                    end = tok.encode(
                        "\n\nWhat is the delivery time for station 59? Give just the time."
                        + right,
                        add_special_tokens=False,
                        return_tensors="pt",
                    ).cuda()
                    ids = torch.cat(
                        [lead, ids[:, : n - lead.numel() - end.numel()], end], 1
                    )
            assert ids.shape == (1, n)
            info = {"input_ids": ids, "context_length": n}
            start = f.seconds()
            _, kv, q = f.prefill(model, ids, obj.query_window)
            packet = obj.compress(kv, q, info)
            raw = sum(t.nbytes for pair in kv for t in pair)
            assert raw == n * 147456
            with path.open("wb") as stream:
                torch.save(packet, stream)
            elapsed = f.seconds() - start
            assert path.stat().st_size * 1740 <= raw * 10
            if hasattr(obj, "recenter"):
                core, fields = obj.inner_packet(packet)
                block = obj.inner_packet.__globals__["block_unpack"](packet[1])
                if block is not None:
                    positions, dcodes, ds = block
                    assert (
                        positions.device.type == "cpu"
                        and dcodes.dtype == torch.uint8
                        and ds.dtype == torch.float16
                    )
                    assert torch.isfinite(ds).all()
                    if positions.ndim == 1:
                        assert (
                            positions.dtype == torch.int32
                            and 0 <= positions.min() <= positions.max() < 288 * n
                        )
                        assert (positions[1:] > positions[:-1]).all()
                        assert (
                            len(positions) * 148
                            == positions.nbytes + dcodes.nbytes + ds.nbytes
                        )
                    else:
                        assert positions.ndim == 3 and positions.shape[:2] == (36, 8)
                        assert (
                            positions.dtype == torch.int16
                            and 0 <= positions.min() <= positions.max() < n
                        )
                        assert (
                            positions.numel() * 74
                            == positions.nbytes + dcodes.nbytes + ds.nbytes
                        )
                delta, scale, *mixture = fields
                assert len(mixture) <= 1 and all(
                    isinstance(v, float) and 0 <= v <= 1 for v in mixture
                )
                assert (
                    delta.shape == (36, 8, 128)
                    and delta.dtype == torch.int8
                    and scale.shape == (36, 8, 1)
                    and scale.dtype == torch.float16
                )
            else:
                core = packet
            (fields, _side), (index, codes, scales) = core
            assert (index[1:] > index[:-1]).all()
            # Count overlap of the high precision representation with the bitmap.
            import zlib

            bitmap = np.unpackbits(
                np.frombuffer(zlib.decompress(fields[3].numpy()), dtype=np.uint8)
            )
            assert not bitmap[index.numpy()].any() and bitmap.sum() == len(fields[4])
            assert ((index % n >= 4) & (index % n < n - 4)).all()
            assert codes.nbytes + scales.nbytes + index.nbytes == 148 * len(index)

            def clone(x):
                if isinstance(x, torch.Tensor):
                    assert x.device.type == "cpu"
                    return x.clone()
                if isinstance(x, (tuple, list)):
                    return type(x)(map(clone, x))
                assert x is None or type(x) in (bool, int, float)
                return x

            buff = io.BytesIO()
            torch.save(clone(packet), buff)
            assert buff.tell() * 1740 <= raw * 10
            item = {
                "n": n,
                "pattern": pattern,
                "encode": elapsed,
                "raw": raw,
                "bytes": path.stat().st_size,
                "cloned_bytes": buff.tell(),
                "ratio": raw / path.stat().st_size,
                "extras": len(index),
                "peak": torch.cuda.max_memory_allocated(),
            }
            check()
            with base.with_suffix(".ref").open("wb") as stream:
                prev = old.compress(kv, q, info)
                assert equal(
                    (old.inner_packet(prev), prev[1]), (obj.inner_packet(packet), block)
                )
                torch.save(prev, stream)
                del prev
            del kv, q, packet, ids
            base.write_text(json.dumps(item))
        else:
            item = json.loads(base.read_bytes())
            with path.open("rb") as stream:
                packet = torch.load(stream, map_location="cpu", weights_only=True)
            timings = []
            for attempt in range(3):
                start = f.seconds()
                layers = obj.decompress(packet)
                timings.append(f.seconds() - start)
                if attempt == 0:
                    assert len(layers) == 36
                    for k, v, m in layers:
                        assert (
                            k.shape == v.shape == (1, 8, n, 128)
                            and k.dtype == v.dtype == torch.bfloat16
                        )
                        assert (
                            m.dtype == torch.bool and m.shape == (1, 8, n) and m.all()
                        )
                        assert k.isfinite().all() and v.isfinite().all()
                    del k, v, m
                if attempt < 2:
                    del layers
            item["restore"] = timings
            start = f.seconds()
            suffix = tok.encode(
                "\nWhere did the last package go?\n",
                add_special_tokens=False,
                return_tensors="pt",
            ).cuda()
            generate(
                model,
                tok,
                layers,
                torch.nn.functional.pad(suffix, (n, 0)),
                n,
                64,
                "delayed",
            )
            item["total"] = item["encode"] + timings[0] + f.seconds() - start
            item["peak"] = max(item["peak"], torch.cuda.max_memory_allocated())
            del packet
            check()
            with base.with_suffix(".ref").open("rb") as stream:
                reference = torch.load(stream, map_location="cpu", weights_only=True)
            times = []
            for attempt in range(3):
                start = f.seconds()
                restored = old.decompress(reference)
                times.append(f.seconds() - start)
                if attempt == 0:
                    assert equal(restored, layers)
                    item["exact_fit176"] = True
                    del layers
                del restored
            item["reference_restore"] = times
            assert item["total"] < 60
            report["cases"].append(item)
        check()
        print(item, flush=True)
    if phase == "decode":
        (here / "results" / (name + "-verify.json")).write_text(
            json.dumps(report, indent=2) + "\n"
        )


test()
