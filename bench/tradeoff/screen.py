"""Paired screening on the fixed development cohort only."""

import io
import json
import random
import sys
from pathlib import Path

import torch
from splits import digest, f, manifest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mixed"))
from experiment import generate, prepare

mode, sample, *arms = sys.argv[1:]
assert mode in ("delayed", "prompt")
rows = random.Random(20261213).sample(manifest("dev"), int(sample))
rows.sort(key=lambda r: (r["limit"], r["length"]), reverse=True)
rows = [r for i, r in enumerate(rows) if min(i % 32, 31 - i % 32) == f.shard]
f.batch = lambda: rows
prepare(rows)
prefixes = torch.load(f.tmp / "prefixes", weights_only=True)
torch.cuda.set_per_process_memory_fraction(
    min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
)
model, tok = f.load_model(), f.tokenizer()
stamp = [p._version for p in model.parameters()]
dst = f.WORK / "tradeoff" / "dev" / f.job
dst.mkdir(parents=True, exist_ok=True)
src = f.ROOT / "highrate/submissions" / arms.pop(0) / "compress.py"
obj = f.codec(src, 1, model, tok)
out = []


@torch.inference_mode()
def run(i, r, model, tok, obj):
    p = prefixes[i]
    s, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
    ids = torch.cat((p, s))[None].cuda()
    n = p.numel() if mode == "delayed" else ids.numel()
    assert (
        digest(p.tolist()) == r["prefix_hash"]
        and digest(s.tolist()) == r["suffix_hash"]
    )
    t = f.seconds()
    _, kv, q = f.prefill(model, ids[:, :n], 32)
    pre = f.seconds() - t
    record = {"raw": 147456 * n, "id": r["id"], "n": n, "task": r["task"], "arms": {}}
    for arm in ["bf16", *arms]:
        torch.cuda.reset_peak_memory_stats()
        t = f.seconds()
        stats = {"pre": pre}
        if arm == "bf16":
            layers = kv
            stats.update(size=record["raw"], direct=False)
        else:
            if mode == "delayed":
                obj.pq_percent = int(arm)
            else:
                obj.sparse_bits, obj.sparse_rows = map(int, arm.split("x"))
            packet = obj.compress(kv, q, {"input_ids": ids[:, :n], "context_length": n})
            buf = io.BytesIO()
            torch.save(packet, buf)
            stats.update(size=buf.tell(), direct=packet[2])
            buf.seek(0)
            layers = obj.decompress(
                torch.load(buf, weights_only=True, map_location="cpu")
            )
            stats["visible"] = int(torch.stack([z[2].sum() for z in layers]).sum())
            del buf, packet
        a = f.seconds()
        pred = generate(model, tok, layers, ids, n, limit, mode)
        b = f.seconds()
        stats.update(
            codec=a - t,
            decode=b - a,
            total=pre + b - t,
            text=pred,
            peak=torch.cuda.max_memory_allocated() / 2**30,
        )
        record["arms"][arm] = stats
        del layers
        assert not f.hooks(model) and stamp == [p._version for p in model.parameters()]
        print(
            i,
            r["task"],
            n,
            arm,
            stats["direct"],
            round(record["raw"] / stats["size"], 2),
            round(stats["total"], 2),
        )
    return record


for i, row in enumerate(rows):
    out.append(run(i, row, model, tok, obj))
del obj, model, tok
labels = f.source(rows, ("answers", "all_classes"))
for rec, row in zip(out, rows, strict=True):
    gold = labels[row["id"]]
    spec = {**row, "answers": gold["answers"], "classes": gold["all_classes"]}
    for z in rec["arms"].values():
        text = z.pop("text")
        z["score"] = float(f.score(spec, text))
        norm = lambda s: " ".join(s.casefold().split())
        z["contains"] = int(
            any(
                norm(a) in norm(text)
                for a in gold["answers"]
                if isinstance(a, str) and norm(a)
            )
        )
(dst / f"{f.shard}.json").write_text(json.dumps(out, allow_nan=False))
