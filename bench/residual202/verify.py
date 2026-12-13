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
    roots = {w.untyped_storage().data_ptr() for w in model.parameters()}

    def check():
        assert not f.hooks(model)
        assert all(p.grad is None for p in model.parameters())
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
            assert path.stat().st_size * 1750 <= raw * 10
            stored = packet
            packet = obj.finalize.__globals__["expand_fields"](stored)
            assert stored[2] == packet[2]
            assert len(packet) in (3, 4)
            if len(packet) == 4 and not packet[2]:
                gaps, large, scales, code = packet[3]
                full = gaps.long()
                full[gaps == 255] = large.long()
                at = full.cumsum(0)
                assert (
                    len(at)
                    and (at[1:] > at[:-1]).all()
                    and at.min() >= 0
                    and at.max() < 576 * n
                )
                assert (
                    code.shape in ((len(at), 16), (len(at), 32))
                    and code.dtype == torch.uint8
                )
                assert (
                    scales.shape == (len(at), 1)
                    and scales.isfinite().all()
                    and (scales > 0).all()
                )
                assert (((at // 2) % n >= 4) & ((at // 2) % n < n - 4)).all()
            if len(packet) == 4 and packet[2]:
                idx, code, scales = packet[3]
                assert idx.shape == (64,) and idx.unique().numel() == 64
                assert idx.min() >= 0 and idx.max() < 288 and idx.dtype == torch.int16
                assert code.shape == (64, 4, 16) and code.dtype == torch.uint8
                assert scales.shape == (64, 4, 1) and scales.isfinite().all()
            if hasattr(obj, "recenter"):
                core, fields = obj.inner_packet(packet)
                block = packet[1]
                if block is not None and not packet[2]:
                    heads, shift, (packed, scales) = block
                    code = obj.finalize.__globals__["plain_bytes"](
                        packed, torch.uint8, (len(heads), 2, 64)
                    )
                    assert heads.dtype == torch.int16
                    assert not heads.numel() or (heads.min() >= 0 and heads.max() < 288)
                    assert shift.shape == (len(heads), 1) and shift.isfinite().all()
                    assert (
                        code.shape == (len(heads), 2, 64) and code.dtype == torch.uint8
                    )
                    assert (
                        scales.shape == (len(heads), 2, 1) and scales.isfinite().all()
                    )
                elif block is not None:
                    for chunk in block if len(block) == 2 else (block,):
                        pos, code, scales = obj.finalize.__globals__["block_unpack"](
                            chunk
                        )
                        assert (
                            pos.shape[:2] == (36, 8)
                            and pos.min() >= 0
                            and pos.max() < n
                        )
                        assert (
                            pos.numel() * 74 == pos.nbytes + code.nbytes + scales.nbytes
                        )
                        assert scales.isfinite().all()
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
            torch.save(clone(stored), buff)
            assert buff.tell() * 1750 <= raw * 10
            item = {
                "n": n,
                "pattern": pattern,
                "direct": packet[2],
                "encode": elapsed,
                "raw": raw,
                "bytes": path.stat().st_size,
                "cloned_bytes": buff.tell(),
                "ratio": raw / path.stat().st_size,
                "extras": len(index),
                "peak": torch.cuda.max_memory_allocated(),
            }
            check()
            del kv, q, stored, packet, ids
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
            del layers, packet
            check()
            assert item["total"] < 60
            report["cases"].append(item)
        check()
        print(item, flush=True)
    if phase == "decode":
        (here / "results" / (name + "-verify.json")).write_text(
            json.dumps(report, indent=2) + "\n"
        )


test()
