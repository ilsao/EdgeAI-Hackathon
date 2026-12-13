"""Full-chat evaluation in separate encoder, decoder and grader processes.

Run with the resident formal worker, prompt=true, split=dev, replication
or lb and names including v13_r180. All variants replay the last prompt
token at position n-1. Never load references in the encoder or decoder.
"""

from collections import Counter
import hashlib
import math
import os
from pathlib import Path
import random
import time

from config import BENCH, DATA, FILES, read, save, sha
from dispatch import POOL
from metrics import agreement, per_answer


BASE = "v13_r180"
BF16 = "matched"
LB_PLAN = BENCH / "v13/results/lb-plan.json"
LB_HASH = "1ebefc12e6d24c6b5aa0054ad4ccf50c6be9d5ec754d3c947a9f953a084ef2f3"
TIMES = ("pre", "compress", "dump", "load", "restore", "decode")


def selection(task):
    split = task["split"]
    if split not in ("dev", "replication", "lb"):
        raise ValueError("Full-chat runs are restricted to dev, replication and English LongBench")
    names = task["names"]
    assert BASE in names and BF16 not in names and len(set(names)) == len(names)
    assert all(name.isidentifier() for name in names)
    if split == "lb":
        root, plan = DATA / "dx-lb", LB_PLAN
        assert sha(plan) == LB_HASH
        rows = read(plan)["rows"]
        assert len(rows) == 156
    else:
        root = DATA / split
        plan = root / "plan.json"
        manifest = read(BENCH / "oj_proxy/results/manifest.json")
        assert sha(plan) == manifest["splits"][split]["sha"]
        rows = read(plan)
    assert len(rows) == len({r["id"] for r in rows})
    random.Random(task.get("seed", 41845)).shuffle(rows)
    if task.get("kinds"):
        kinds = set(task["kinds"])
        rows = [r for r in rows if r.get("kind", r.get("task")) in kinds]
    rows = rows[task.get("start", 0):task.get("stop")]
    assert rows and 1 <= task["parts"] <= 512
    assert all(4096 <= r["cut"] < r["n"] <= 16384 and r["limit"] > 0 for r in rows)
    return root, sha(plan), rows


def locked(names):
    digests = {}
    for name in names:
        directory = FILES / name
        assert (directory / "compress.py").stat().st_size <= 2**20
        assert (directory / "assets.pt").stat().st_size <= 100 * 2**20
        digests[name] = {f: sha(directory / f) for f in ("compress.py", "assets.pt")}
    assert digests[BASE] == read(BENCH / "v13/v13_r180.json")
    return digests


def branch(name, codec, packet):
    if packet[0] == "extended":
        return "extended"
    if packet[0] == "direct":
        return "merged" if packet[1][1] is None else "joint"
    if name == BASE:
        return "online_fit" if packet[1] is not None else "shared"
    return "fallback" if getattr(codec, "direct_steps", 0) else "shared"


def clean(model):
    assert all(not (m._forward_hooks or m._forward_pre_hooks) for m in model.modules())
    return [w._version for w in model.parameters()]


def process(task, phase, root, rows, scratch):
    import torch
    from common import load_model, tokenizer
    from continuation import complete_batched
    from profile_kv import module
    from teacher import ids
    from upstream import prefill

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()

    def verify(layers, n):
        assert len(layers) == 36
        checks = []
        for key, value, mask in layers:
            assert key.shape == value.shape == (1, 8, n, 128)
            assert key.dtype == value.dtype == torch.bfloat16
            assert mask.shape == key.shape[:3] and mask.dtype == torch.bool
            checks.extend((key.isfinite().all(), value.isfinite().all(), mask[:, :, :-1].any(-1).all()))
        assert torch.stack(checks).all()
        return int(torch.stack([m.sum() for _, _, m in layers]).sum())

    def greedy(layers, x, limit):
        # Truncate both the tensors and their masks. The single suffix token
        # computes the first logit, exactly as for the uncompressed reference.
        n = x.size(1)
        prefix = [tuple(t[:, :, :-1] for t in layer) for layer in layers]
        output = []

        def observe(mod, args, out):
            output.append(out.logits[0, -1].argmax())

        with model.register_forward_hook(observe):
            begin = clock()
            text = complete_batched(model, tok, prefix, x, n - 1, limit)
            elapsed = clock() - begin
        tokens = torch.stack(output).tolist()
        stopped = tokens[-1] in stops
        assert len(tokens) <= limit and (stopped or len(tokens) == limit)
        assert tok.decode(tokens, skip_special_tokens=True) == text
        return dict(text=text, tokens=tokens, decode=elapsed, steps=len(tokens),
                    eos=stopped, early=stopped and len(tokens) < limit,
                    truncated=not stopped, over16=len(tokens) > 16 or (not stopped and limit >= 16))

    def encode(x, order, key):
        torch.cuda.reset_peak_memory_stats()
        t = clock()
        kv, q, _ = prefill(model, x, None, 32)
        pre = clock() - t
        peak = torch.cuda.max_memory_allocated()
        raw = sum(t.nbytes for pair in kv for t in pair)
        n = x.size(1)
        assert raw == n * 147456 and clean(model) == stamp
        costs = {}
        for name in order:
            codec = codecs[name]
            path = scratch / f"{key}-{name}.pt"
            torch.cuda.reset_peak_memory_stats()
            t = clock()
            packet = codec.compress(kv, q, dict(input_ids=x, context_length=n))
            a = clock()
            with path.open("wb") as stream:
                torch.save(packet, stream)
            b = clock()
            size = path.stat().st_size
            assert 0 < size <= 2 * raw and clean(model) == stamp
            item = dict(raw=raw, size=size, sha=sha(path), branch=branch(name, codec, packet),
                        pre=pre, compress=a-t, dump=b-a, encode_peak=max(peak, torch.cuda.max_memory_allocated()))
            if hasattr(codec, "direct_demand"):
                # Diagnostic only. Never pass this extra computation to the codec.
                ready = modules[name].demand(kv, q, codec.params["demand"])
                item.update(demand=ready, gate=bool(codec.direct_steps and ready >= codec.direct_demand),
                            cap=codec.direct_steps)
            costs[name] = item
            del packet
        return dict(cost=costs)

    def decode(x, order, key, limit, record):
        n = x.size(1)
        torch.cuda.reset_peak_memory_stats()
        t = clock()
        kv, q, _ = prefill(model, x, None, 32)
        pre = clock() - t
        baseline = greedy(kv, x, limit)
        record["bf16"] = dict(pre=pre, decode=baseline["decode"], peak=torch.cuda.max_memory_allocated())
        record["answers"] = {BF16: baseline}
        del kv, q
        assert clean(model) == stamp
        for name in order:
            item = record["cost"][name]
            path = scratch / f"{key}-{name}.pt"
            assert path.stat().st_size == item["size"] and sha(path) == item["sha"]
            torch.cuda.reset_peak_memory_stats()
            t = clock()
            with path.open("rb") as stream:
                packet = torch.load(stream, map_location="cpu", weights_only=True)
            a = clock()
            layers = codecs[name].decompress(packet)
            b = clock()
            assert branch(name, codecs[name], packet) == item["branch"]
            visible = verify(layers, n)
            answer = greedy(layers, x, limit)
            record["answers"][name] = answer
            item.update(load=a-t, restore=b-a, decode=answer["decode"], visible=visible,
                        decode_peak=torch.cuda.max_memory_allocated())
            item["total"] = math.fsum(item[k] for k in TIMES)
            assert clean(model) == stamp
            del layers, packet
        return record

    if not rows:
        save(scratch / f"{phase}.json", {})
        return
    torch.cuda.set_per_process_memory_fraction(min(1., 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    t = clock()
    model, tok = load_model(), tokenizer()
    startup = dict(model=clock() - t, codecs={})
    stamp = clean(model)
    names = task["names"]
    modules, codecs = {}, {}
    for name in names:
        t = clock()
        modules[name] = module(name)
        codec = modules[name].KVCompressor(model if phase == "encode" else None, tok)
        startup["codecs"][name] = clock() - t
        assert codec.query_window == 32 and not hasattr(codec, "observe_prefill") and clean(model) == stamp
        codecs[name] = codec
    save(scratch / f"{phase}.json", startup)
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
    template = tok.apply_chat_template([dict(role="user", content="BODY")], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    tail = template.partition("BODY")[2]
    assert tail.startswith("<|im_end|>\n<|im_start|>assistant\n")
    suffix = tok.encode(tail, add_special_tokens=False)
    assert suffix
    for j, row in enumerate(rows):
        key = row["id"]
        path = scratch / f"{key}.json"
        i = (j + task["part"]) % len(names)
        order = names[i:] + names[:i]
        with torch.inference_mode():
            x = ids(row, False, root)
            assert x.size(1) == row["n"] and x[0, -len(suffix):].tolist() == suffix
            if phase == "encode":
                record = encode(x, order, key)
            else:
                record = decode(x, order, key, row["limit"], read(path))
        save(path, record)
        print(task["tag"], phase, j + 1, len(rows), key, row["n"],
              {k: (v["branch"], round(v["raw"]/v["size"], 1), round(v.get("total", v["compress"]), 2))
               for k, v in record["cost"].items()})


def grade(task, root, rows, scratch):
    longbench = task["split"] == "lb"
    if longbench:
        from lbmetrics import score
        from reference import scores
    result = []
    for row in rows:
        key = row["id"]
        path = root / f"{key}.refs"
        assert sha(path) == row["refs"]
        refs = read(path)
        record = read(scratch / f"{key}.json")
        answers = record.pop("answers")
        values = {}
        for name, answer in answers.items():
            text = answer["text"]
            if longbench:
                value = scores(text, refs["answers"])
                value["lb"] = float(score(row["task"], text, refs["answers"], refs["classes"]))
            else:
                value = per_answer(text, refs)
            value.update(agreement=agreement(text, answers[BF16]["text"]),
                         token_match=answer["tokens"] == answers[BF16]["tokens"],
                         same_v13=agreement(text, answers[BASE]["text"]))
            value.update({k: answer[k] for k in ("steps", "eos", "early", "truncated", "over16")})
            values[name] = value
        result.append(dict(id=key, kind=row.get("kind", row.get("task")), n=row["n"],
                           cut=row["n"] - 1, limit=row["limit"], scores=values, **record))
    return result


def run_prompt(task, phase):
    assert phase in ("encode", "decode", "grade")
    root, digest, rows = selection(task)
    part = task["part"]
    assert 0 <= part < task["parts"]
    rows = rows[part::task["parts"]]
    scratch = Path(os.environ["SCRATCH_EVAL"]) / task["tag"] / str(part)
    meta = dict(tag=task["tag"], split=task["split"], part=part, plan=digest,
                job=os.environ["SLURM_JOB_ID"], host=os.uname().nodename,
                files=locked(task["names"]), source=sha(Path(__file__)),
                selection=hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest())
    if phase == "encode":
        save(scratch / "meta.json", meta)
    else:
        assert read(scratch / "meta.json") == meta
    if phase == "grade":
        init = {p: read(scratch / f"{p}.json") for p in ("encode", "decode")}
        result = grade(task, root, rows, scratch)
        save(POOL / "results" / task["tag"] / f"{part}.json", dict(**meta, init=init, rows=result))
        print("grade", task["tag"], len(result))
    else:
        process(task, phase, root, rows, scratch)


def report(rows, name, primary):
    a = [r["scores"][name] for r in rows]
    base = [r["scores"][BF16] for r in rows]
    ref = [r["scores"][BASE] for r in rows]
    costs = [r["cost"][name] for r in rows]
    elapsed = sorted(c["total"] for c in costs)
    raw, size = (sum(c[k] for c in costs) for k in ("raw", "size"))
    out = dict(n=len(rows), raw=raw, size=size, ratio=raw / size,
               branches=dict(Counter(c["branch"] for c in costs)),
               gate=sum(bool(c.get("gate")) for c in costs),
               agreement=sum(s["agreement"] for s in a) / len(rows),
               times={k: math.fsum(c[k] for c in costs) / len(rows) for k in (*TIMES, "total")},
               max_seconds=elapsed[-1], p95_seconds=elapsed[math.ceil(.95 * len(rows)) - 1],
               over60=sum(t > 60 for t in elapsed),
               peak_bytes=max(max(c["encode_peak"], c["decode_peak"]) for c in costs))
    for k in ("early", "truncated", "over16", "token_match", "same_v13"):
        out[k] = sum(s[k] for s in a)
    for k in ("exact", "contains", "f1", "lb" if primary == "lb" else "normalized"):
        total = math.fsum(s[k] for s in base)
        score = math.fsum(s[k] for s in a)
        v13 = math.fsum(s[k] for s in ref)
        eligible = sum(s[k] == 1 for s in base)
        kept = sum(y[k] == s[k] == 1 for y, s in zip(base, a))
        out[k] = dict(score=score, bf16=total, v13=v13, delta_v13=score-v13,
                      performance=100 * score / total if total else None,
                      gap_pp=100 * (score-v13) / total if total else None,
                      retained=kept, bf16_correct=eligible,
                      retention=100 * kept / eligible if eligible else None,
                      wins_v13=sum(s[k] > y[k] for s, y in zip(a, ref)),
                      losses_v13=sum(s[k] < y[k] for s, y in zip(a, ref)))
    return out


def summarize(tag):
    directory = POOL / "results" / tag
    spec = read(directory / "run.json")
    assert spec["tag"] == tag and spec["prompt"]
    _, digest, expected = selection(spec)
    names = spec["names"]
    primary = "lb" if spec["split"] == "lb" else "exact"
    rows, shards = [], []
    for i in range(spec["parts"]):
        path = directory / f"{i}.json"
        item = read(path)
        assert item["tag"] == tag and item["part"] == i and item["plan"] == digest
        assert item["split"] == spec["split"] and set(item["files"]) == set(names)
        if i == 0:
            files, source = item["files"], item["source"]
        assert item["files"] == files and item["source"] == source
        chosen = expected[i::spec["parts"]]
        assert [r["id"] for r in item["rows"]] == [r["id"] for r in chosen]
        for r, e in zip(item["rows"], chosen):
            assert r["n"] == e["n"] == r["cut"] + 1 and r["limit"] == e["limit"]
            assert set(r["scores"]) == {BF16, *names} and set(r["cost"]) == set(names)
            for c in r["cost"].values():
                assert c["raw"] == r["n"] * 147456 and 0 < c["size"] <= 2 * c["raw"]
                assert c["total"] == math.fsum(c[k] for k in TIMES)
        rows.extend(item["rows"])
        shards.append(dict(part=i, sha=sha(path), host=item["host"], job=item["job"], init=item["init"]))
    assert files[BASE] == read(BENCH / "v13/v13_r180.json")

    def grouped(key):
        return {v: {name: report([r for r in rows if key(r) == v], name, primary) for name in names}
                for v in sorted(set(key(r) for r in rows))}

    def window(r):
        bf = r["scores"][BF16]
        return "over16" if bf["over16"] else ("short_eos" if bf["eos"] else "censored")

    result = dict(tag=tag, split=spec["split"], n=len(rows), primary=primary,
                  protocol="complete_chat_replay_n_minus_1", plan=digest, files=files,
                  source=source, shards=shards,
                  all={name: report(rows, name, primary) for name in names},
                  by_kind=grouped(lambda r: r["kind"]), by_bf16_window=grouped(window),
                  by_branch={}, paired={})
    for name in names:
        labels = sorted(set(r["cost"][name]["branch"] for r in rows))
        result["by_branch"][name] = {
            label: report([r for r in rows if r["cost"][name]["branch"] == label], name, primary)
            for label in labels
        }
        result["paired"][name] = {
            side: [r["id"] for r in rows if op(r["scores"][name][primary], r["scores"][BASE][primary])]
            for side, op in (("wins_v13", lambda a, b: a > b), ("losses_v13", lambda a, b: a < b))
        }
        stats = result["all"][name]
        print(tag, name, stats["n"], stats["ratio"], stats["branches"], stats[primary], stats["max_seconds"])
    save(directory / "summary.json", result)
    return result
