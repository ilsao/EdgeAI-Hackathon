"""Separate programs for prefill, decode and scoring. Same token sequences in both modes."""

import hashlib
import io
import json
import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fixed"))
from splits import digest, f, manifest

MODE = ("delayed", "prompt")
VARIANTS = ("control", "static", "online")
DIR = f.WORK / "mixed"
CANDIDATE = DIR / "candidate"


def read(p):
    return json.loads(p.read_bytes())


def batch(split):
    seed, n = (20261213, 64) if split == "dev" else (8642026, 96)
    rows = random.Random(seed).sample(manifest(split), n)
    # Balance maximum decode budgets, not outcomes.
    rows.sort(key=lambda r: (r["limit"], r["length"]), reverse=True)
    groups = [[] for _ in range(16)]
    for i, r in enumerate(rows):
        j = i % 16
        groups[15 - j if (i // 16) % 2 else j].append(r)
    return groups[f.shard]


def prepare(rows):
    f.prepare()
    prefixes = torch.load(f.tmp / "prefixes", weights_only=True)
    for i, (r, prefix) in enumerate(zip(rows, prefixes, strict=True)):
        suffix, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
        assert digest(prefix.tolist()) == r["prefix_hash"]
        assert digest(suffix.tolist()) == r["suffix_hash"] and limit == r["limit"]


def save(m):
    buf = io.BytesIO()
    torch.save(m, buf)
    return buf.tell()


def pack_mid(kv, width):
    # Matched-byte position ablation, computed only inside the encoder.
    start = (kv[0][0].shape[2] - width) // 2
    x = torch.stack([t[0, :, start : start + width] for pair in kv for t in pair])
    x = x.float().view(36, 2, 8, width, 4, 32)
    scale = (x.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 7).half()
    code = (x / scale).round().clamp(-7, 7).byte() + 7
    return (code[..., ::2] + 16 * code[..., 1::2]).cpu(), scale.cpu()


def apply_mid(layers, details):
    codes, scale = details
    codes = codes.cuda()
    x = torch.stack((codes % 16, codes // 16), -1).flatten(-2)
    x = ((x.float() - 7) * scale.cuda()).flatten(-2).bfloat16()
    width = x.shape[3]
    start = (layers[0][0].shape[2] - width) // 2
    for i, (k, v, _) in enumerate(layers):
        k[0, :, start : start + width] = x[i, 0]
        v[0, :, start : start + width] = x[i, 1]


def encode(obj, model, ids, path, mid):
    start = f.seconds()
    _, kv, q = f.prefill(model, ids, obj.query_window)
    raw = sum(t.nbytes for pair in kv for t in pair)
    info = {"input_ids": ids, "context_length": ids.numel()}
    core = obj.encode_packet(kv, q, info)
    common = f.seconds() - start
    detail = obj.tail(kv, ids)
    elapsed = f.seconds() - start - common
    then = f.seconds()
    factor = obj.choose(kv, ids, core, detail)
    online = f.seconds() - then
    if mid and detail is not None:
        alt = pack_mid(kv, detail[0].shape[3])
        with path.with_suffix(".mid").open("wb") as out:
            torch.save((core, alt, 1.0), out)
    del kv, q
    payload = (core, detail, factor)
    start = f.seconds()
    with path.open("wb") as stream:
        torch.save(payload, stream)
    dump = f.seconds() - start
    sizes = {
        "control": save(core),
        "static": save((core, detail, 1.0)),
        "online": path.stat().st_size,
    }
    assert sizes["static"] == sizes["online"] and max(sizes.values()) <= 2 * raw
    if mid and detail is not None:
        sizes["middle"] = path.with_suffix(".mid").stat().st_size
        assert sizes["middle"] == sizes["static"]
    return {
        "raw": raw,
        "sizes": sizes,
        "width": detail[0].size(3) if detail is not None else 0,
        "multiplier": factor,
        "common": common,
        "tail_seconds": elapsed,
        "search_seconds": online,
        "dump": dump,
        "peak": torch.cuda.max_memory_allocated(),
    }


def generate(model, tok, layers, ids, n, limit, mode):
    if mode == "prompt":
        layers = [tuple(t[:, :, :-1] for t in layer) for layer in layers]
        n -= 1
    return f.complete_batched(model, tok, layers, ids, n, limit)


def decode(obj, model, tok, ids, n, limit, mode, path, item, split):
    start = f.seconds()
    with path.open("rb") as stream:
        payload = torch.load(stream, map_location="cpu", weights_only=True)
    load = f.seconds() - start
    core, detail, factor = payload
    texts = {}
    cost = {}
    for name in VARIANTS:
        if name == "control" and detail is None:
            continue
        if name == "online" and factor == 1:
            continue
        packet = {
            "control": (core, None, 1),
            "static": (core, detail, 1),
            "online": payload,
        }[name]
        start = f.seconds()
        layers = obj.decompress(packet)
        assert len(layers) == 36 and all(
            k.shape == v.shape == (1, 8, n, 128)
            and k.dtype == v.dtype == torch.bfloat16
            and mask.shape == (1, 8, n)
            and mask.dtype == torch.bool
            for k, v, mask in layers
        )
        texts[name] = generate(model, tok, layers, ids, n, limit, mode)
        cost[name] = load + f.seconds() - start
        del layers
    for name in ("control", "online"):
        if name not in texts:
            texts[name], cost[name] = texts["static"], cost["static"]
    if "middle" in item["sizes"]:
        with path.with_suffix(".mid").open("rb") as stream:
            old, alt, _ = torch.load(stream, map_location="cpu", weights_only=True)
        layers = obj.decompress((old, None, 1.0))
        apply_mid(layers, alt)
        texts["middle"] = generate(model, tok, layers, ids, n, limit, mode)
        del layers
    if split == "dev":
        _, full, q = f.prefill(model, ids[:, :n], obj.query_window)
        del q
        texts["base"] = generate(model, tok, full, ids, n, limit, mode)
        del full
    item.update(
        texts=texts,
        decode=cost,
        peak=max(item["peak"], torch.cuda.max_memory_allocated()),
    )


@torch.inference_mode()
def compute(rows, encoding, split):
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    stamp = [w._version for w in model.parameters()]
    obj = f.codec(
        CANDIDATE / "compress.py",
        1,
        model if encoding else None,
        tok if encoding else None,
    )
    prefixes = torch.load(f.tmp / "prefixes", weights_only=True)
    for i, (r, prefix) in enumerate(zip(rows, prefixes, strict=True)):
        for mode in MODE:
            path = f.tmp / f"{i}.{mode}.pt"
            meta = f.tmp / f"{i}.{mode}.json"
            torch.cuda.reset_peak_memory_stats()
            if encoding and mode == "delayed":
                ids = prefix[None].cuda()
            else:
                suffix, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
                assert limit == r["limit"]
                ids = torch.cat((prefix, suffix))[None].cuda()
            n = r["cut"] if mode == "delayed" else r["length"]
            if encoding:
                assert ids.numel() == n
                item = encode(
                    obj, model, ids, path, split == "validation" and mode == "prompt"
                )
            else:
                item = read(meta)
                decode(obj, model, tok, ids, n, r["limit"], mode, path, item, split)
            assert not f.hooks(model) and stamp == [
                w._version for w in model.parameters()
            ]
            meta.write_text(json.dumps(item))
            print("encoded" if encoding else "decoded", i, mode, flush=True)


def grade(rows, split):
    if split == "dev":
        ref = {
            r["id"]: r
            for i in range(16)
            for r in read(f.WORK / "fixed/1019548" / f"{i}.json")
        }
    else:
        ref = {
            r["id"]: r
            for i in range(16)
            for r in read(f.WORK / "oj864/1020686" / f"{i}.json")
        }
    labels = f.source(rows, ("answers", "all_classes"))
    results = []

    def norm(s):
        return " ".join(s.casefold().split())

    for i, r in enumerate(rows):
        x = labels[r["id"]]
        spec = {**r, "answers": x["answers"], "classes": x["all_classes"]}
        refs = [norm(s) for s in x["answers"] if isinstance(s, str) and norm(s)]
        assert refs
        prev = ref[r["id"]]
        result = {"id": r["id"], "task": r["task"], "suffix": r["length"] - r["cut"]}
        for mode in MODE:
            item = read(f.tmp / f"{i}.{mode}.json")
            texts = item.pop("texts")
            records = {}
            for key, output in texts.items():
                clean = norm(output)
                records[key] = {
                    "lb": float(f.score(spec, output)),
                    "contains": float(any(s in clean for s in refs)),
                    "exact": float(clean in refs),
                }
            if split == "validation":
                p = prev[mode]
                records["base"] = {
                    "lb": p["base"],
                    "contains": p["base_contains"],
                    "exact": p["base_exact"],
                }
            if split == "validation" or mode == "delayed":
                old = prev[mode] if split == "validation" else prev
                item["ref_match"] = all(
                    [
                        old["pred"] == records["control"]["lb"],
                        old["base"] == records["base"]["lb"],
                        old["size"] == item["sizes"]["control"],
                    ]
                )
            item["scores"] = records
            result[mode] = item
        results.append(result)
    folder = DIR / f.job
    folder.mkdir(exist_ok=True)
    (folder / f"{f.shard}.json").write_text(json.dumps(results))
    print("graded", len(results))


if __name__ == "__main__":
    phase, split = sys.argv[1:]
    assert split in ("dev", "validation")
    lock = read(HERE / "results/lock.json")
    assert all(
        hashlib.sha256((CANDIDATE / k).read_bytes()).hexdigest() == v
        for k, v in lock.items()
    )
    rows = batch(split)
    f.batch = lambda: rows
    if phase == "prepare":
        prepare(rows)
    elif phase == "grade":
        grade(rows, split)
    else:
        assert phase in ("encode", "decode")
        compute(rows, phase == "encode", split=split)
