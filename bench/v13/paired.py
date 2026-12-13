"""Compare pinned v13 and candidates on the same newly frozen delayed questions."""

import hashlib
import importlib.util
import os
import struct
import sys
import time
from pathlib import Path

import reference
import torch
from common import load_model, prefill, tokenizer
from config import DATA, FILES, read, save, sha
from config import HERE as PROXY
from continuation import complete_batched
from metrics import agreement, per_answer
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent
BASE = "v13_r180"
EXACT = "v13_exact"
phase, split, *variants = sys.argv[1:]
assert split in ("dev", "replication")
names = (BASE, EXACT, *variants)
manifest = PROXY / "results/manifest.json"
root = DATA / split
assert sha(root / "plan.json") == read(manifest)["splits"][split]["sha"]
scratch = Path(os.environ["SCRATCH_EVAL"])
job = os.environ["SLURM_ARRAY_JOB_ID"]
rank = int(os.environ["SLURM_ARRAY_TASK_ID"])
plan = [r for r in read(root / "plan.json") if r["rank"] == rank]
sources = {
    p: sha(HERE / p)
    for p in (
        "paired.py",
        "reference.py",
        "../common.py",
        "../distill/continuation.py",
        "../oj_proxy/metrics.py",
        "../oj_proxy/config.py",
    )
}
locks = {name: read(HERE / (name + ".json")) for name in names}
for name, files in locks.items():
    assert set(files) == {"compress.py", "assets.pt"}
    for file, digest in files.items():
        p = FILES / name / file
        assert (
            p.stat().st_size <= (1 if file == "compress.py" else 100) * 2**20
            and sha(p) == digest
        )
meta = dict(
    split=split,
    rank=rank,
    job=job,
    sources=sources,
    locks=locks,
    manifest=sha(manifest),
)
if phase == "encode":
    save(scratch / "meta.json", meta)
else:
    assert read(scratch / "meta.json") == meta


def codec(name, model, tok):
    spec = importlib.util.spec_from_file_location(name, FILES / name / "compress.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    obj = mod.KVCompressor(model, tok)
    assert obj.query_window == 32
    return obj


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def clean(model):
    assert all(not (m._forward_hooks or m._forward_pre_hooks) for m in model.modules())
    return [w._version for w in model.parameters()]


def tokens(row, prefix):
    n = row["cut" if prefix else "n"]
    with (root / (row["id"] + ".ids")).open("rb") as f:
        b = f.read(4 * n)
    assert hashlib.sha256(b).hexdigest() == row["prefix" if prefix else "sha"]
    return torch.tensor(struct.unpack(f"<{n}I", b), device="cuda")[None]


def packet_path(r, name):
    return scratch / (r["id"] + name + ".pt")


def manual(model, tok, layers, n, limit, **kwargs):
    decoded = reference.greedy_decode(
        model,
        tok,
        layers,
        n,
        max_new_tokens=limit,
        eos_ids=reference.eos_token_ids(model, tok),
        **kwargs,
    )
    return tok.decode(decoded, skip_special_tokens=True)


def encode(model, tok, objects, r, order, stamp):
    prefix = tokens(r, True)
    n = r["cut"]
    torch.cuda.reset_peak_memory_stats()
    t = clock()
    _, kv, q = prefill(model, prefix, 32)
    pre = clock() - t
    peak = torch.cuda.max_memory_allocated()
    raw = sum(x.nbytes for pair in kv for x in pair)
    assert raw == n * 147456 and len(q) == 36
    cost = {}
    for name in order:
        torch.cuda.reset_peak_memory_stats()
        path = packet_path(r, name)
        t = clock()
        blob = objects[name].compress(kv, q, {"input_ids": prefix, "context_length": n})
        a = clock()
        with path.open("wb") as f:
            torch.save(blob, f)
        b = clock()
        size = path.stat().st_size
        assert 0 < size <= 2 * raw and clean(model) == stamp
        cost[name] = dict(
            n=n,
            raw=raw,
            size=size,
            pre=pre,
            compress=a - t,
            dump=b - a,
            encode_peak=max(peak, torch.cuda.max_memory_allocated()),
        )
        del blob
    del kv, q
    return {"cost": cost}


def forced(model, layers, suffix, targets, n):
    # Both teachers and predictions see the same BF16 greedy answer history.
    ids = torch.cat([suffix, targets[:-1]])[None]
    pos = torch.arange(n, n + ids.size(1), device="cuda")
    cache = DynamicCache.from_legacy_cache([x[:2] for x in layers])
    out = model(
        input_ids=ids,
        position_ids=pos[None],
        cache_position=pos,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=len(targets),
    )
    return out.logits[0].float().log_softmax(-1)


def fidelity(teacher, trial, targets):
    diff = teacher - trial
    return dict(
        n=len(targets),
        top=int((teacher.argmax(1) == trial.argmax(1)).sum()),
        kl=float((teacher.exp() * diff).sum()),
        dnll=float(diff.gather(1, targets[:, None]).sum()),
    )


def unpack(obj, r, name):
    path = packet_path(r, name)
    t = clock()
    with path.open("rb") as f:
        blob = torch.load(f, map_location="cpu", weights_only=True)
    a = clock()
    layers = obj.decompress(blob)
    b = clock()
    return layers, a - t, b - a


def validate(layers, n):
    assert len(layers) == 36
    checks = []
    for k, v, m in layers:
        assert (
            k.shape == v.shape == (1, 8, n, 128)
            and k.dtype == v.dtype == torch.bfloat16
        )
        assert m.shape == (1, 8, n) and m.dtype == torch.bool
        checks.extend((m.all(), k.isfinite().all(), v.isfinite().all()))
    assert torch.stack(checks).all()


def bitwise_equal(left, right):
    checks = []
    for x, y in zip(left, right, strict=True):
        for a, b in zip(x, y, strict=True):
            dtype = torch.int16 if a.dtype == torch.bfloat16 else torch.bool
            checks.append((a.view(dtype) == b.view(dtype)).all())
    return bool(torch.stack(checks).all())


def decode(model, tok, objects, r, order, stamp):
    packet = read(scratch / (r["id"] + ".json"))
    ids = tokens(r, False)
    n, limit = r["cut"], r["limit"]
    suffix = ids[0, n:]
    manual_output = {}
    if split == "dev":
        first, whole, q = prefill(model, ids, 32)
        manual_output["bf16"] = manual(
            model,
            tok,
            [(k, v, None) for k, v in whole],
            ids.size(1),
            limit,
            first_token=first,
        )
        del q, whole
    _, kv, q = prefill(model, ids[:, :n], 32)
    del q
    next_ids = []

    def log_next(mod, args, out):
        next_ids.append(out.logits[0, -1].argmax())

    with model.register_forward_hook(log_next):
        base = complete_batched(model, tok, kv, ids, n, limit)
    # A long suffix can span multiple prefill chunks. Only the final chunk
    # yields an answer token.
    targets = torch.stack(next_ids[(len(suffix) - 1) // 128 :])
    assert tok.decode(targets.tolist(), skip_special_tokens=True) == base
    teacher = forced(model, kv, suffix, targets, n)
    if split == "dev":
        manual_output["matched"] = manual(
            model,
            tok,
            [(k, v, None) for k, v in kv],
            n,
            limit,
            force_ids=suffix.tolist(),
        )
    del kv
    texts = {}
    tf = {}
    for name in order:
        cost = packet["cost"][name]
        assert cost["size"] == packet_path(r, name).stat().st_size
        torch.cuda.reset_peak_memory_stats()
        layers, load, restore = unpack(objects[name], r, name)
        validate(layers, n)
        t = clock()
        texts[name] = complete_batched(model, tok, layers, ids, n, limit)
        elapsed = clock() - t
        cost.update(
            load=load,
            restore=restore,
            decode=elapsed,
            decode_peak=torch.cuda.max_memory_allocated(),
            visible=288 * n,
        )
        tf[name] = fidelity(teacher, forced(model, layers, suffix, targets, n), targets)
        if split == "dev":
            manual_output[name] = manual(
                model, tok, layers, n, limit, force_ids=suffix.tolist()
            )
        del layers
        assert clean(model) == stamp
    # Separate from timing. Compare all K, V and masks, including signed zero.
    original = unpack(objects[BASE], r, BASE)[0]
    repacked = unpack(objects[EXACT], r, EXACT)[0]
    equal = bitwise_equal(original, repacked)
    packet.update(
        bf16=base,
        texts=texts,
        tf=tf,
        manual=manual_output,
        equal_kv=equal,
        equal_text=texts[BASE] == texts[EXACT],
    )
    assert clean(model) == stamp
    print("compare", r["id"], equal, packet["equal_text"])
    return packet


def grade():
    rows = []
    for r in plan:
        path = root / (r["id"] + ".refs")
        assert sha(path) == r["refs"]
        refs = read(path)
        pkt = read(scratch / (r["id"] + ".json"))
        base = pkt.pop("bf16")
        texts = pkt.pop("texts")
        manual_outputs = pkt.pop("manual")
        if manual_outputs:
            pkt["manual"] = {
                k: {
                    **reference.scores(t, refs),
                    "agreement": int(
                        reference.norm(t) == reference.norm(manual_outputs["bf16"])
                    ),
                }
                for k, t in manual_outputs.items()
            }
        versions = {
            k: {**per_answer(t, refs), "agreement": agreement(t, base)}
            for k, t in texts.items()
        }
        rows.append(
            dict(
                id=r["id"],
                kind=r["kind"],
                bin=r["bin"],
                mode="delayed",
                bf16=per_answer(base, refs),
                versions=versions,
                **pkt,
            )
        )
    save(DATA / "v13" / job / f"{rank}.json", dict(**meta, rows=rows))
    print("graded", job, rank, len(rows))


def compute():
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    model, tok = load_model(), tokenizer()
    stamp = clean(model)
    # Decoder objects only receive the tokenizer, to catch model dependencies.
    objects = {
        name: codec(name, model if phase == "encode" else None, tok) for name in names
    }
    assert clean(model) == stamp
    task = encode if phase == "encode" else decode
    with torch.inference_mode():
        for i, r in enumerate(plan):
            offset = (i + rank) % len(names)
            start = clock()
            pkt = task(model, tok, objects, r, names[offset:] + names[:offset], stamp)
            save(scratch / (r["id"] + ".json"), pkt)
            print(phase, i + 1, len(plan), r["cut"], round(clock() - start, 3))


if phase == "grade":
    grade()
else:
    compute()
