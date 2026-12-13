"""Delayed RULER and QuALITY regression on the original fresh174 holdout.

The resident formal worker calls run_regress(task, phase) in three processes.
Run this file with one experiment tag to audit all 16 graded shards.
"""

from collections import defaultdict
import hashlib
import io
import math
import os
from pathlib import Path
import struct
import sys
import time

from config import BENCH, FILES, WORK, read, save, sha
from dispatch import POOL


DATA = WORK / "fresh174/1021419"
PLAN = DATA / "plan.json"
DIGEST = "a3c50bc53d168fe2eca7d28ee947e38bb9746cec2fb9ac53b2c80b5ac37691af"
SOURCE = Path(__file__).resolve()
BASE = "matched"


def plan():
    assert sha(PLAN) == DIGEST == sha(BENCH / "fresh174/results/plan.json")
    manifest = read(PLAN)
    rows = manifest["rows"]
    assert len(rows) == len({r["id"] for r in rows}) == 468
    groups = defaultdict(list)
    for r in rows:
        assert 4096 <= r["cut"] < r["length"] <= 16384 and 0 <= r["shard"] < 16
        assert (r["task"] == "quality") == (r["bucket"] == 0)
        groups[r["doc"]].append(r)
    assert len(groups) == 213
    for group in groups.values():
        assert len({(r["shard"], r["cut"], r["prefix_sha256"], r["bucket"]) for r in group}) == 1
        assert len(group) == (1 if group[0]["bucket"] else 4)
    return manifest, groups


def metadata(task):
    names = task["names"]
    assert task["parts"] == 16 and 0 <= task["part"] < 16
    assert len(names) == len(set(names)) and names and BASE not in names
    files = {}
    for name in names:
        assert name.isidentifier()
        folder = FILES / name
        assert (folder / "compress.py").stat().st_size <= 2**20
        assert (folder / "assets.pt").stat().st_size <= 100 * 2**20
        files[name] = {f: sha(folder / f) for f in ("compress.py", "assets.pt")}
        if name == "v13_r180":
            assert files[name] == read(BENCH / "v13/v13_r180.json")
    helpers = {name: sha(BENCH / name) for name in
               ("common.py", "distill/continuation.py", "ruler/evaluate_ruler.py")}
    return dict(split="regress", mode="delayed", files=files, plan=DIGEST,
                source=sha(SOURCE), helpers=helpers, part=task["part"], tag=task["tag"],
                job=os.environ["SLURM_JOB_ID"], host=os.uname().nodename)


def token_bytes(row, prefix):
    if prefix:
        path, n, digest = DATA / (row["doc"] + ".prefix"), row["cut"], row["prefix_sha256"]
    else:
        path = DATA / (row["id"] + ".suffix")
        n, digest = row["length"] - row["cut"], row["suffix_sha256"]
    buf = path.read_bytes()
    assert hashlib.sha256(buf).hexdigest() == digest and len(buf) == 4 * n
    return struct.unpack(f"<{n}I", buf)


def clean(model):
    assert all(not (m._forward_hooks or m._forward_pre_hooks) for m in model.modules())
    return [w._version for w in model.parameters()]


def validate(layers, n):
    import torch
    assert len(layers) == 36
    checks, visible = [], []
    for layer in layers:
        assert len(layer) in (2, 3)
        k, v = layer[:2]
        assert k.shape == v.shape == (1, 8, k.size(2), 128)
        assert 1 <= k.size(2) <= n and k.dtype == v.dtype == torch.bfloat16
        checks.extend((k.isfinite().all(), v.isfinite().all()))
        if len(layer) == 3:
            mask = layer[2]
            assert mask.shape == k.shape[:3] and mask.dtype == torch.bool
            checks.append(mask.any(-1).all())
            visible.append(mask.sum())
        else:
            visible.append(k.new_tensor(k.size(2) * 8, dtype=torch.long))
    assert torch.stack(checks).all()
    return int(torch.stack(visible).sum())


def process(task, phase, groups, scratch):
    import torch
    from common import load_model, prefill, tokenizer
    from continuation import complete_batched
    from profile_kv import module

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()

    def ids(row, prefix):
        return torch.tensor(token_bytes(row, prefix), device="cuda")[None]

    torch.cuda.set_per_process_memory_fraction(min(1., 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    model, tok = load_model(), tokenizer()
    stamp = clean(model)
    names = task["names"]
    codecs = {name: module(name).KVCompressor(model if phase == "encode" else None, tok)
              for name in names}
    assert clean(model) == stamp
    assert all(c.query_window == 32 and not hasattr(c, "observe_prefill") for c in codecs.values())

    def encode(row, order):
        # Only the prefix exists in this process's input tensors. Never
        # materialize a full prompt and slice after model prefill.
        x = ids(row, True)
        n = row["cut"]
        assert x.shape == (1, n)
        torch.cuda.reset_peak_memory_stats()
        t = clock()
        _, kv, queries = prefill(model, x, 32)
        pre = clock() - t
        peak = torch.cuda.max_memory_allocated()
        raw = sum(z.nbytes for pair in kv for z in pair)
        assert raw == 147456 * n and clean(model) == stamp
        cost = {}
        for name in order:
            torch.cuda.reset_peak_memory_stats()
            t = clock()
            packet = codecs[name].compress(kv, queries, dict(input_ids=x, context_length=n))
            a = clock()
            buf = io.BytesIO()
            torch.save(packet, buf)
            b = clock()
            size = buf.tell()
            assert 0 < size <= 2 * raw and clean(model) == stamp
            data = buf.getbuffer()
            (scratch / f"{row['doc']}-{name}.pt").write_bytes(data)
            cost[name] = dict(raw=raw, size=size, sha256=hashlib.sha256(data).hexdigest(),
                              pre=pre, compress=a-t, dump=b-a,
                              encode_peak=max(peak, torch.cuda.max_memory_allocated()))
            del packet, data, buf
        return dict(doc=row["doc"], cut=n, prefix_sha256=row["prefix_sha256"], cost=cost)

    def decode(group, order, item):
        row = group[0]
        n = row["cut"]
        assert (item["doc"], item["cut"], item["prefix_sha256"]) == (row["doc"], n, row["prefix_sha256"])
        assert set(item["cost"]) == set(order)
        answers = {}

        def questions(layers):
            result = {}
            for r in group:
                # complete_batched creates a fresh DynamicCache for each question.
                x = torch.nn.functional.pad(ids(r, False), (n, 0))
                assert x.shape == (1, r["length"])
                torch.cuda.reset_peak_memory_stats()
                start = clock()
                prediction = complete_batched(model, tok, layers, x, n, r["limit"])
                result[r["id"]] = dict(text=prediction, decode=clock()-start,
                                       peak=torch.cuda.max_memory_allocated())
                assert clean(model) == stamp
            return result

        for name in order:
            cost = item["cost"][name]
            path = scratch / f"{row['doc']}-{name}.pt"
            assert path.stat().st_size == cost["size"] and sha(path) == cost["sha256"]
            torch.cuda.reset_peak_memory_stats()
            t = clock()
            packet = torch.load(path, map_location="cpu", weights_only=True)
            a = clock()
            layers = codecs[name].decompress(packet)
            b = clock()
            cost.update(load=a-t, restore=b-a, restore_peak=torch.cuda.max_memory_allocated(),
                        visible=validate(layers, n))
            assert clean(model) == stamp
            del packet
            answers[name] = questions(layers)
            del layers
        # Only now fetch original prefix tokens for the matched BF16 run.
        x = ids(row, True)
        torch.cuda.reset_peak_memory_stats()
        t = clock()
        _, layers, queries = prefill(model, x, 32)
        item["bf16"] = dict(pre=clock()-t, encode_peak=torch.cuda.max_memory_allocated())
        del queries
        answers[BASE] = questions(layers)
        return dict(**item, answers=answers)

    with torch.inference_mode():
        for j, (doc, group) in enumerate(groups.items()):
            offset = (j + task["part"]) % len(names)
            order = names[offset:] + names[:offset]
            path = scratch / (doc + ".json")
            start = clock()
            item = encode(group[0], order) if phase == "encode" else decode(group, order, read(path))
            save(path, item)
            print(task["tag"], phase, j+1, len(groups), doc, len(group), round(clock()-start, 3), flush=True)


def grade(task, groups, manifest, scratch):
    # Require every generation in this shard before opening any labeled data.
    packets = {doc: read(scratch / (doc + ".json")) for doc in groups}
    for doc, item in packets.items():
        assert set(item["answers"]) == {BASE, *task["names"]}
        for answers in item["answers"].values():
            assert set(answers) == {r["id"] for r in groups[doc]}
            assert all(isinstance(a["text"], str) for a in answers.values())
    import pyarrow.parquet as pq
    sys.path.insert(0, str(BENCH / "ruler"))
    from evaluate_ruler import metric
    from protocol import parquet
    quality = DATA.parent / ("quality-" + manifest["quality_revision"] + ".parquet")
    assert sha(quality) == manifest["quality_sha256"]
    tables = {0: pq.read_table(quality, columns=["article_id", "question_unique_id", "gold_label", "difficult"])}
    for bucket in {g[0]["bucket"] for g in groups.values()} - {0}:
        path = parquet(bucket)
        assert path.parent.name == manifest["ruler_revision"]
        tables[bucket] = pq.read_table(path, columns=["task", "answer"])
    rows = []
    for doc, packet in packets.items():
        answers = packet.pop("answers")
        packet["questions"] = list(answers[BASE])
        packet["kind"] = "ruler" if groups[doc][0]["bucket"] else "quality"
        for r in groups[doc]:
            ref = tables[r["bucket"]].slice(r["index"], 1).to_pylist()[0]
            key = r["id"]
            row = dict(id=key, doc=doc, kind=packet["kind"], task=r["task"], bucket=r["bucket"],
                       cut=r["cut"], length=r["length"], suffix_sha256=r["suffix_sha256"],
                       prefix_sha256=r["prefix_sha256"], scores={}, cost={})
            if r["bucket"]:
                assert ref["task"] == r["task"]
            else:
                assert ref["question_unique_id"] == r["qid"]
                assert "q" + str(ref["article_id"]) == doc
                assert 1 <= int(ref["gold_label"]) <= 4
                row["hard"] = int(ref["difficult"])
                assert row["hard"] in (0, 1)
            for name, group in answers.items():
                a = group[key]
                text = a["text"]
                score = dict(agreement=int(text == answers[BASE][key]["text"]))
                if r["bucket"]:
                    score["score"] = metric(r["task"], text, ref["answer"])
                else:
                    value = text.strip().casefold()
                    score["invalid"] = value not in {"a", "b", "c", "d"}
                    score["score"] = float(value == "abcd"[int(ref["gold_label"]) - 1])
                row["scores"][name] = score
                if name == BASE:
                    row["bf16"] = dict(**packet["bf16"], decode=a["decode"], decode_peak=a["peak"])
                else:
                    c = packet["cost"][name]
                    row["cost"][name] = dict(**c, decode=a["decode"],
                                             decode_peak=max(c["restore_peak"], a["peak"]))
            rows.append(row)
    return dict(rows=rows, packets=list(packets.values()))


def run_regress(task, phase):
    assert phase in ("encode", "decode", "grade")
    manifest, all_groups = plan()
    rank = task["part"]
    groups = {k: g for k, g in all_groups.items() if g[0]["shard"] == rank}
    meta = metadata(task)
    scratch = Path(os.environ["SCRATCH_EVAL"]) / task["tag"] / str(rank)
    if phase == "encode":
        save(scratch / "meta.json", meta)
    else:
        assert read(scratch / "meta.json") == meta
    if phase == "grade":
        result = grade(task, groups, manifest, scratch)
        save(POOL / "results" / task["tag"] / f"{rank}.json", dict(**meta, **result))
        print("grade", task["tag"], len(result["rows"]), len(result["packets"]))
    else:
        process(task, phase, groups, scratch)


def summarize(tag):
    root = POOL / "results" / tag
    spec = read(root / "run.json")
    assert spec["regress"] and spec["parts"] == 16
    names = spec["names"]
    _, groups = plan()
    expected = {r["id"]: r for g in groups.values() for r in g}
    paths = [root / f"{i}.json" for i in range(16)]
    parts = [read(p) for p in paths]
    rows, packets, shards = [], {}, []
    for rank, (path, part) in enumerate(zip(paths, parts, strict=True)):
        assert part["part"] == rank and part["tag"] == tag and part["plan"] == DIGEST
        assert all(part[k] == parts[0][k] for k in ("files", "helpers", "source"))
        assert set(part["files"]) == set(names)
        shards.append(dict(part=rank, sha256=sha(path), job=part["job"], host=part["host"]))
        for packet in part["packets"]:
            doc = packet["doc"]
            assert doc not in packets and groups[doc][0]["shard"] == rank
            assert set(packet["questions"]) == {r["id"] for r in groups[doc]}
            packets[doc] = packet
        for row in part["rows"]:
            ref = expected.pop(row["id"])
            assert ref["shard"] == rank
            assert all(row[k] == ref[k] for k in ("doc", "cut", "length", "task",
                                                   "prefix_sha256", "suffix_sha256", "bucket"))
            assert set(row["cost"]) == set(names) and set(row["scores"]) == {BASE, *names}
            assert all(0 <= s["score"] <= 1 for s in row["scores"].values())
            for name, cost in row["cost"].items():
                shared = packets[row["doc"]]["cost"][name]
                assert all(cost[k] == v for k, v in shared.items())
                assert cost["raw"] == 147456 * row["cut"] and 0 < cost["size"] <= 2 * cost["raw"]
            rows.append(row)
    assert not expected and set(packets) == set(groups)

    def subset(items):
        docs = {r["doc"] for r in items}
        base = [r["scores"][BASE]["score"] for r in items]
        total = math.fsum(base)
        output = dict(questions=len(items), packets=len(docs), bf16=total, candidates={})
        for name in names:
            costs = [r["cost"][name] for r in items]
            enc = [packets[d]["cost"][name] for d in docs]
            raw, size = (sum(c[k] for c in enc) for k in ("raw", "size"))
            latency = sorted(sum(c[k] for k in ("pre", "compress", "dump", "load", "restore", "decode"))
                             for c in costs)
            scores = [r["scores"][name] for r in items]
            values = [s["score"] for s in scores]
            output["candidates"][name] = dict(
                score=math.fsum(values), performance=100 * math.fsum(values) / total if total else None,
                correct=base.count(1), retained=sum(b == 1 and a == 1 for a, b in zip(values, base)),
                wins=sum(a > b for a, b in zip(values, base)), losses=sum(a < b for a, b in zip(values, base)),
                agreement=sum(s["agreement"] for s in scores) / len(items),
                invalid=sum(s.get("invalid", False) for s in scores),
                raw=raw, size=size, ratio=raw / size, peak_gib=max(max(c["encode_peak"], c["decode_peak"])
                                                               for c in costs) / 2**30,
                time_mean=math.fsum(latency) / len(items), time_p95=latency[math.ceil(.95*len(items))-1],
                time_max=latency[-1])
        return output

    report = dict(tag=tag, files=parts[0]["files"], helpers=parts[0]["helpers"],
                  source=parts[0]["source"], plan=DIGEST, shards=shards, all=subset(rows))
    for key in ("quality", "ruler"):
        report[key] = subset([r for r in rows if r["kind"] == key])
    report["quality_hard"] = subset([r for r in rows if r.get("hard")])
    report["ruler_non_niah"] = subset([r for r in rows if r["bucket"] and not r["task"].startswith("niah")])
    save(root / "regression.json", report)
    return report


if __name__ == "__main__":
    result = summarize(sys.argv[1])
    for key in ("all", "quality", "quality_hard", "ruler", "ruler_non_niah"):
        print(key, result[key])
