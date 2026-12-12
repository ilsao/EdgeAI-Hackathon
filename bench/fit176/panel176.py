"""LongBench dev and RACE train developer comparisons with equal examples."""

import hashlib
import io
import json
from pathlib import Path

import splits
import torch
from dev import evaluate, f
from dev import metrics as drift
from mc import DATA, metrics, panel

HERE = Path(__file__).resolve().parent
OUT = f.WORK / "fit176"
SRC = f.ROOT / "highrate/submissions/project175"


def size(x):
    b = io.BytesIO()
    torch.save(x, b)
    return b.tell()


def control(model, tok):
    hashes = json.loads((HERE.parent / "project175/project175.json").read_bytes())
    assert all(
        hashlib.sha256((SRC / n).read_bytes()).hexdigest() == v
        for n, v in hashes.items()
    )
    return f.codec(SRC / "compress.py", 1, model, tok)


def load():
    splits.configure("dev")
    splits.prepare("dev")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 35 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        return f.load_model(), f.tokenizer()


def items(mode, count):
    if mode != "direct":
        for ix in range(f.shard, count * 16, 16):
            yield (
                "race",
                ix,
                torch.load(DATA / f"prefix{ix}.pt", weights_only=True)[None].cuda(),
            )
    for i, p in enumerate(
        torch.load(f.tmp / "prefixes", weights_only=True)[
            : None if count == 15 else count
        ]
    ):
        if mode == "direct":
            s, _ = torch.load(f.tmp / f"suffix{i}", weights_only=True)
            yield "prompt", i, torch.cat([p, s])[None].cuda()
        else:
            yield "delayed", i, p[None].cuda()


def truncate(kv):
    return [tuple(x[:, :, :-1] for x in group[:2]) for group in kv]


def labels(model, tok, mode, ix, kv, ids):
    if mode == "race":
        return panel(
            model, tok, kv, torch.load(DATA / f"dev{ix}.pt", weights_only=True)
        )
    s, limit = torch.load(f.tmp / f"suffix{ix}", weights_only=True)
    if mode == "prompt":
        return evaluate(model, truncate(kv), [(ids[0, -1:].tolist(), min(limit, 32))])
    return evaluate(model, kv, [(s.tolist(), min(limit, 24))])


def grade(model, tok, mode, kv, gold):
    if mode == "race":
        return metrics(model, tok, kv, gold)
    return drift(model, truncate(kv) if mode == "prompt" else kv, gold)[0]


def finish(rows):
    out = OUT / f.job
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{f.shard}.json").write_text(json.dumps(rows, allow_nan=False))


def read(job):
    return [
        r
        for sh in range(16)
        for r in json.loads((OUT / job / f"{sh}.json").read_bytes())
    ]


def summarize(rows, job):
    result = {}
    for tag in ("race", "delayed", "prompt"):
        xs = [r for r in rows if r["mode"] == tag]
        if not xs:
            continue
        print(tag, len(xs))
        group = {}
        for method in xs[0]["scores"]:
            vals = torch.tensor([r["scores"][method] for r in xs], dtype=torch.float64)
            item = {}
            if tag == "race":
                vals = vals.flatten(0, 1)
                item.update(right=int(vals[:, 2].sum()), invalid=int(vals[:, 3].sum()))
            item["mean"] = vals.mean(0).tolist()
            if method != "bf16":
                item["ratio"] = sum(x["n"] * 147456 for x in xs) / sum(
                    x["size"][method] for x in xs
                )
            group[method] = item
            print(method, item)
        result[tag] = {"n": len(xs), "results": group}
    (HERE / "results" / (job + ".json")).write_text(json.dumps(result, indent=2) + "\n")
