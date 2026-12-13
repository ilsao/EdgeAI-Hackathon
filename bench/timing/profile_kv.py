"""Long-generation stress tests and paired timing on the fixed development panel."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from continuation import complete_batched
from fd import f
from speed import HERE, MODES, build

TEMP = Path(os.environ["SCRATCH_EVAL"])
N = 16384


def loc(job, stage, i):
    dest = f.WORK / "timing" / str(job) / stage
    dest.mkdir(exist_ok=True, parents=True)
    return dest / f"{i}.json"


def test_input(tok):
    # The tasks span continuous prose and tables. No benchmark articles or solutions.
    def text(x):
        return tok.encode(x, add_special_tokens=False)

    left, right = tok.apply_chat_template(
        [{"role": "user", "content": "CONTENT"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split("CONTENT")
    lines = []
    for i in range(1600):
        s = (i * 131 + f.shard * 7) % 1009
        count = (s * 53 + 19) % 309
        if f.shard % 2:
            lines.append(
                f"On day {i}, station {s} received {count} crates, sent {count // 2} to the next town, and asked the warehouse to retain the rest.\n"
            )
        else:
            lines.append(
                f"Day {i} | Station {s} | Received {count} | Shipped {count // 2} | Stored {count - count // 2}\n"
            )
    task = [
        "List the first 100 days as a markdown table. Include all numeric fields and one complete row per day.",
        "Write a detailed report of at least 900 words on these records. Include examples, trends and a summary.",
        "Reproduce the first 150 original entries verbatim, one entry per line. Start with day zero.",
        "For the first 90 days, identify each station and calculate its retained share. Include your arithmetic for each day.",
    ][(f.shard // 2) % 4]
    p = text(left)
    tail = text("\n\n" + task + right)
    ids = p + text("".join(lines))[: N - len(p) - len(tail)] + tail
    assert len(ids) == N
    return torch.tensor([ids], device="cuda")


def instrument(obj, stats):
    g = obj.finalize.__globals__
    for k in ("measure", "replay_prefix", "choose_direct", "head_refine"):
        fn = g[k]

        def timed(*args, k=k, fn=fn, **kwargs):
            t = f.seconds()
            value = fn(*args, **kwargs)
            stats[k] = stats.get(k, 0.0) + f.seconds() - t
            if k == "measure":
                stats["forecast"] = value[-1][0].numel()
            if k == "replay_prefix":
                stats["prefix_calls"] = stats.get("prefix_calls", 0) + 1
            return value

        g[k] = timed


def cohort(tok, stage):
    if stage == "stress":
        yield 0, test_input(tok), 512
    else:
        import splits
        from panel176 import items

        splits.configure("dev")
        splits.prepare("dev")
        for _, ix, ids in items("direct", 15):
            _, limit = torch.load(f.tmp / f"suffix{ix}", weights_only=True)
            yield ix, ids, limit


@torch.inference_mode()
def test(stage, enc):
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    stamp = [p._version for p in model.parameters()]
    build(TEMP)
    records = []
    modes = MODES[f.shard % len(MODES) :] + MODES[: f.shard % len(MODES)]
    for ix, ids, limit in cohort(tok, stage):
        n = ids.numel()
        assert 4096 <= n <= 16384
        h = hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
        meta = TEMP / f"{ix}.json"
        r = (
            {"n": n, "hash": h, "limit": limit, "views": {}}
            if enc
            else json.loads(meta.read_bytes())
        )
        assert (r["n"], r["hash"], r["limit"]) == (n, h, limit)
        for mode in modes:
            src = TEMP / mode / "compress.py"
            obj = f.codec(src, 1, model if enc else None, tok if enc else None)
            path = TEMP / f"{ix}-{mode}.pt"
            torch.cuda.reset_peak_memory_stats()
            if enc:
                stats = {}
                if stage == "stress":
                    instrument(obj, stats)
                t = f.seconds()
                _, kv, q = f.prefill(model, ids, obj.query_window)
                a = f.seconds()
                pkt = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
                b = f.seconds()
                with path.open("wb") as file:
                    torch.save(pkt, file)
                c = f.seconds()
                z = path.stat().st_size
                assert z * 1851 <= n * 1474560
                v = {
                    "pre": a - t,
                    "compress": b - a,
                    "dump": c - b,
                    "bytes": z,
                    "ratio": 147456 * n / z,
                    "direct": pkt[2],
                    "stats": stats,
                    "peak": torch.cuda.max_memory_allocated() / 2**30,
                }
                r["views"][mode] = v
                del kv, q, pkt
            else:
                v = r["views"][mode]
                t = f.seconds()
                with path.open("rb") as file:
                    pkt = torch.load(file, map_location="cpu", weights_only=True)
                layers = obj.decompress(pkt)
                a = f.seconds()
                layers = [tuple(t[:, :, :-1] for t in layer) for layer in layers]
                calls = []

                def count(*args, calls=calls):
                    calls.append(None)

                with model.register_forward_hook(count):
                    output = complete_batched(model, tok, layers, ids, n - 1, limit)
                b = f.seconds()
                v.update(
                    restore=a - t,
                    decode=b - a,
                    tokens=len(calls),
                    peak=max(v["peak"], torch.cuda.max_memory_allocated() / 2**30),
                )
                v["total"] = sum(
                    v[x] for x in ("pre", "compress", "dump", "restore", "decode")
                )
                v["digest"] = hashlib.sha256(output.encode()).hexdigest()
                if stage == "aware":
                    v["answer"] = output
                del layers, pkt
            print(
                ix,
                mode,
                n,
                {
                    k: v[k]
                    for k in ("direct", "compress", "peak", "stats", "total", "tokens")
                    if k in v
                },
                flush=True,
            )
            del obj
            assert not f.hooks(model) and stamp == [
                p._version for p in model.parameters()
            ]
        if enc:
            meta.write_text(json.dumps(r, allow_nan=False))
        else:
            records.append(r)
    del model, tok
    if not enc:
        if stage == "aware":
            import splits

            rows = splits.fixed_batch("dev")
            refs = f.source(rows, ("answers", "all_classes"))
            for item, row in zip(records, rows, strict=True):
                entry = refs[row["id"]]
                spec = {
                    **row,
                    "answers": entry["answers"],
                    "classes": entry["all_classes"],
                }
                for v in item["views"].values():
                    v["score"] = float(f.score(spec, v.pop("answer")))
        loc(f.job, stage, f.shard).write_text(json.dumps(records, allow_nan=False))


def report(job, stage):
    records = [
        r for sh in range(16) for r in json.loads(loc(job, stage, sh).read_bytes())
    ]
    assert len(records) == (16 if stage == "stress" else 240)
    assert len({r["hash"] for r in records}) == len(records)
    results = {"job": job, "n": len(records), "arms": {}}
    for name in MODES:
        views = [r["views"][name] for r in records]

        def stats(x):
            return [float(np.mean(x)), float(np.percentile(x, 95)), float(max(x))]

        t = {
            k: stats([r[k] for r in views])
            for k in ("pre", "compress", "dump", "restore", "decode", "tokens", "total")
        }
        t.update(
            ceiling=sum(
                r["tokens"] >= a["limit"] for a, r in zip(records, views, strict=True)
            ),
            late=sum(r["total"] >= 60 for r in views),
            over45=sum(r["total"] >= 45 for r in views),
            peak=max(r["peak"] for r in views),
            direct=sum(r["direct"] for r in views),
            unchanged=sum(
                r["views"]["reference"]["digest"] == r["views"][name]["digest"]
                for r in records
            ),
            ratio=sum(r["n"] * 147456 for r in records)
            / sum(r["bytes"] for r in views),
        )
        if stage == "stress":
            for k in (
                "forecast",
                "measure",
                "replay_prefix",
                "choose_direct",
                "head_refine",
            ):
                t[k] = stats([r["stats"].get(k, 0.0) for r in views])
        else:
            t["score"] = sum(r["score"] for r in views)
        results["arms"][name] = t
        print(name, t)
    (HERE / "results" / f"{stage}.json").write_text(
        json.dumps(results, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    stage, phase = sys.argv[1:3]
    if phase == "report":
        report(sys.argv[3], stage)
    else:
        test(stage, phase == "encode")
