"""Paired LongBench diagnostic with the upstream token split, prefill and manual GQA."""

import hashlib
import importlib.util
import io
import os
import struct
import sys
import time
from pathlib import Path

import torch
from common import load_model, tokenizer
from config import DATA, FILES, read, save, sha
from lbmetrics import score
from lbplan import FOLDER, HERE, MANIFEST
from reference import eos_token_ids, greedy_decode, norm, rotate_half, scores

phase = sys.argv[1]
job = os.environ["SLURM_ARRAY_JOB_ID"]
rank = int(os.environ["SLURM_ARRAY_TASK_ID"])
temp = Path(os.environ["SCRATCH_EVAL"])
audit = read(MANIFEST)
assert all(sha(HERE / p) == digest for p, digest in audit["source"].items())
plan = [r for r in audit["rows"] if r["rank"] == rank]
BASE, EXACT, JOINT = "v13_r180", "v13_exact", "v13_joint"
names = (BASE, EXACT, JOINT)
locks = {v: read(HERE / f"{v}.json") for v in names}
for v, items in locks.items():
    assert all(sha(FILES / v / p) == digest for p, digest in items.items())
meta = {
    "job": job,
    "rank": rank,
    "source": sha(HERE / "lb_run.py"),
    "plan": sha(MANIFEST),
    "locks": locks,
}
if phase == "encode":
    save(temp / "meta.json", meta)
else:
    assert read(temp / "meta.json") == meta


# From https://github.com/ilsao/EdgeAI-Hackathon/blob/11033b57f74cf15ef73c2ad68400e3e7c40db18f/harness/lib.py
def prefill(model, input_ids, compressor, query_window):
    """Run prefill, call compressor.observe_prefill per layer, return
    (kv list, queries list (last W), first_token_logits)."""
    layers = model.model.layers
    S = input_ids.shape[1]
    W = S if query_window is None or query_window <= 0 else min(query_window, S)
    q_tail = [None] * len(layers)
    handles = []

    def make_hook(li):
        # official: observe_prefill is called after each layer's attention
        def hook(mod, args, kwargs, output):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"]
            B, T, _ = hs.shape
            hd = mod.head_dim
            q = mod.q_norm(mod.q_proj(hs).view(B, T, -1, hd)).transpose(1, 2)
            k = mod.k_norm(mod.k_proj(hs).view(B, T, -1, hd)).transpose(1, 2)
            v = mod.v_proj(hs).view(B, T, -1, hd).transpose(1, 2)
            c, s = cos.unsqueeze(1), sin.unsqueeze(1)
            q = q * c + rotate_half(q) * s
            k = k * c + rotate_half(k) * s
            q_tail[li] = q[:, :, -W:].contiguous().clone()
            if hasattr(compressor, "observe_prefill"):
                compressor.observe_prefill(
                    li, hs.clone(), q.contiguous(), k.contiguous(), v.contiguous()
                )

        return hook

    try:
        for i, layer in enumerate(layers):
            handles.append(
                layer.self_attn.register_forward_hook(make_hook(i), with_kwargs=True)
            )
        out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    cache = out.past_key_values
    kv = []
    for i in range(len(layers)):
        if hasattr(cache, "layers"):
            k, v = cache.layers[i].keys, cache.layers[i].values
        else:
            k, v = cache.key_cache[i], cache.value_cache[i]
        kv.append((k, v))
    logits = out.logits[0, -1].float()
    del out
    return kv, q_tail, logits


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def load_codec(v, model, tok):
    spec = importlib.util.spec_from_file_location(v, FILES / v / "compress.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    obj = mod.KVCompressor(model, tok)
    assert obj.query_window == 32 and not hasattr(obj, "observe_prefill")
    return obj


def ids(row, partial):
    n = row["cut" if partial else "n"]
    with (FOLDER / (row["id"] + ".ids")).open("rb") as stream:
        b = stream.read(4 * n)
    assert hashlib.sha256(b).hexdigest() == row["prefix" if partial else "sha"]
    return torch.tensor(struct.unpack(f"<{n}I", b), device="cuda")[None]


def clean(model):
    assert all(not (m._forward_hooks or m._forward_pre_hooks) for m in model.modules())
    return [w._version for w in model.parameters()]


def encode(model, tok, objs, r, order, stamp):
    x = ids(r, True)
    n = r["cut"]
    torch.cuda.reset_peak_memory_stats()
    t = now()
    kv, q, _ = prefill(model, x, objs[BASE], 32)
    pre = now() - t
    peak = torch.cuda.max_memory_allocated()
    assert sum(a.nbytes for pair in kv for a in pair) == 147456 * n
    costs = {}
    for v in order:
        torch.cuda.reset_peak_memory_stats()
        t = now()
        blob = objs[v].compress(
            kv, q, {"input_ids": x, "context_length": n, "query_window": 32}
        )
        a = now()
        buf = io.BytesIO()
        torch.save(blob, buf)
        b = now()
        size = buf.tell()
        (temp / (r["id"] + v + ".pt")).write_bytes(buf.getbuffer())
        del blob, buf
        assert 0 < size <= 2 * 147456 * n and clean(model) == stamp
        costs[v] = dict(
            n=n,
            raw=n * 147456,
            size=size,
            pre=pre,
            compress=a - t,
            dump=b - a,
            encode_peak=max(peak, torch.cuda.max_memory_allocated()),
        )
    return {"cost": costs}


def decode(model, tok, objs, r, order, stamp):
    item = read(temp / (r["id"] + ".json"))
    x = ids(r, False)
    n = r["cut"]
    eos = eos_token_ids(model, tok)
    suffix = x[0, n:].tolist()

    def greedy(cache, length, **kw):
        y = greedy_decode(
            model, tok, cache, length, max_new_tokens=r["limit"], eos_ids=eos, **kw
        )
        return tok.decode(y, skip_special_tokens=True)

    texts = {}
    for key, partial in [("full", False), ("matched", True)]:
        prompt = x[:, :n] if partial else x
        kv, q, logits = prefill(model, prompt, None, 1)
        cache = [(k, v, None) for k, v in kv]
        if partial:
            texts[key] = greedy(cache, n, force_ids=suffix)
        else:
            texts[key] = greedy(cache, x.size(1), first_token=int(logits.argmax()))
        del kv, q, logits, cache

    def unpack(v):
        path = temp / (r["id"] + v + ".pt")
        assert path.stat().st_size == item["cost"][v]["size"]
        t = now()
        with path.open("rb") as f:
            packet = torch.load(f, map_location="cpu", weights_only=True)
        a = now()
        layers = objs[v].decompress(packet)
        b = now()
        return layers, a - t, b - a

    for v in order:
        torch.cuda.reset_peak_memory_stats()
        layers, load, restore = unpack(v)
        assert len(layers) == 36
        for k, val, m in layers:
            assert (
                k.shape == val.shape == (1, 8, n, 128)
                and k.dtype == val.dtype == torch.bfloat16
            )
            assert m.shape == (1, 8, n) and m.dtype == torch.bool and m.all()
            assert k.isfinite().all() and val.isfinite().all()
        del k, val, m
        t = now()
        texts[v] = greedy(layers, n, force_ids=suffix)
        item["cost"][v].update(
            load=load,
            restore=restore,
            decode=now() - t,
            visible=n * 288,
            decode_peak=torch.cuda.max_memory_allocated(),
        )
        del layers
        assert clean(model) == stamp
    a, b = unpack(BASE)[0], unpack(EXACT)[0]
    item["equal_kv"] = all(
        torch.equal(u.view(torch.uint8), v.view(torch.uint8))
        for p, q in zip(a, b, strict=True)
        for u, v in zip(p, q, strict=True)
    )
    item["equal_text"] = texts[BASE] == texts[EXACT]
    item["texts"] = texts
    return item


def grade():
    rows = []
    for r in plan:
        ref = FOLDER / (r["id"] + ".refs")
        assert sha(ref) == r["refs"]
        gold = read(ref)
        item = read(temp / (r["id"] + ".json"))
        texts = item.pop("texts")
        by_version = {}
        for key, text in texts.items():
            by_version[key] = {
                **scores(text, gold["answers"]),
                "lb": float(score(r["task"], text, gold["answers"], gold["classes"])),
                "same_full": int(norm(text) == norm(texts["full"])),
                "same_matched": int(norm(text) == norm(texts["matched"])),
            }
        rows.append({"id": r["id"], "task": r["task"], "scores": by_version, **item})
    save(DATA / "v13-lb-runs" / job / f"{rank}.json", dict(**meta, rows=rows))
    print("graded", job, rank, len(rows))


def compute():
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    model, tok = load_model(), tokenizer()
    stamp = clean(model)
    objects = {
        v: load_codec(v, model if phase == "encode" else None, tok) for v in names
    }
    assert clean(model) == stamp
    func = encode if phase == "encode" else decode
    with torch.inference_mode():
        for i, r in enumerate(plan):
            j = (i + rank) % len(names)
            t = now()
            item = func(model, tok, objects, r, names[j:] + names[:j], stamp)
            save(temp / (r["id"] + ".json"), item)
            print(phase, i + 1, len(plan), r["task"], r["cut"], round(now() - t, 2))


if phase == "grade":
    grade()
else:
    compute()
