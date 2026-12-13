"""Run one mode in two model processes across LongBench, RULER and QuALITY."""

import json
import os
import sys
import time

import torch
from balance import ROOT, shards
from settings import JOB, QFILE, QHASH, TMP, sha
from trial import cases, clean, context, predict
from validation import DIGEST, HERE, SHARD, locked, read

sys.path.insert(0, str(HERE.parent / "mixed"))
import experiment as mixed
from experiment import f, generate

phase, mode = sys.argv[1:]
assert mode in ("delayed", "prompt")
folder, rows, name, locks = locked()
if mode == "prompt":
    assert read(HERE / "results/agnostic.json")["breakthrough"]
allocation = read(HERE / "balance.json")[mode]["assignment"]
lb = [r for r in mixed.manifest("validation") if allocation["lb"][r["id"]] == SHARD]
ext = [
    (key, g)
    for m, key, g in cases(rows)
    if m == mode and allocation["ext"][key] == SHARD
]
f.batch = lambda: lb
dest = ROOT / "fastval" / JOB / mode


def save(path, x):
    path.write_text(json.dumps(x, allow_nan=False))


def items():
    prefixes = torch.load(TMP / "prefixes", weights_only=True)
    for i, (row, p) in enumerate(zip(lb, prefixes, strict=True)):
        s, limit = torch.load(TMP / f"suffix{i}", weights_only=True)
        assert (
            limit == row["limit"]
            and mixed.digest(p.tolist()) == row["prefix_hash"]
            and mixed.digest(s.tolist()) == row["suffix_hash"]
        )
        n = row["cut" if mode == "delayed" else "length"]
        ids = (p if phase == "encode" and mode == "delayed" else torch.cat([p, s]))[
            None
        ].cuda()
        yield "lb", i, n, ids, row
    for i, (_, group) in enumerate(ext):
        n = group[0]["cut" if mode == "delayed" else "length"]
        ids = context(folder, group[0], mode) if phase == "encode" else None
        yield "ext", i, n, ids, group


@torch.inference_mode()
def run():
    enc = phase == "encode"
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    stamp = clean(model)
    obj = f.codec(
        f.ROOT / "highrate/submissions" / name / "compress.py",
        1,
        model if enc else None,
        tok if enc else None,
    )
    assert obj.query_window == 32 and clean(model) == stamp
    for suite, i, n, ids, info in items():
        torch.cuda.reset_peak_memory_stats()
        packet = TMP / f"{suite}-{i}.pt"
        meta = TMP / f"{suite}-{i}.json"
        if enc:
            assert ids.numel() == n
            t = f.seconds()
            _, kv, q = f.prefill(model, ids, 32)
            a = f.seconds()
            blob = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
            b = f.seconds()
            with packet.open("wb") as out:
                torch.save(blob, out)
            c = f.seconds()
            size = packet.stat().st_size
            assert 0 < size and 175 * size <= 147456 * n
            v = {"compress": b - a, "dump": c - b, "size": size}
            record = {
                "mode": mode,
                "n": n,
                "raw": 147456 * n,
                "pre": a - t,
                "timing": v,
                "encode_peak": torch.cuda.max_memory_allocated(),
            }
            del blob, kv, q
        else:
            record = read(meta)
            v = record["timing"]
            assert record["n"] == n and v["size"] == packet.stat().st_size
            t = f.seconds()
            with packet.open("rb") as src:
                blob = torch.load(src, map_location="cpu", weights_only=True)
            a = f.seconds()
            layers = obj.decompress(blob)
            b = f.seconds()
            v.update(load=a - t, restore=b - a)
            del blob
            assert len(layers) == 36 and all(
                k.shape == v1.shape == (1, 8, n, 128)
                and k.dtype == v1.dtype == torch.bfloat16
                and mask.shape == (1, 8, n)
                and mask.dtype == torch.bool
                for k, v1, mask in layers
            )
            if suite == "lb":
                assert ids.numel() == info["length"]
                t = f.seconds()
                v["text"] = generate(model, tok, layers, ids, n, info["limit"], mode)
                v["decode"] = f.seconds() - t
            else:
                v["answers"] = predict(folder, model, tok, layers, info, n, mode)
            record["decode_peak"] = torch.cuda.max_memory_allocated()
            del layers
        assert stamp == clean(model)
        save(meta, record)
        print(phase, suite, i, n, round(f.seconds() - t, 3), flush=True)


def grade():
    import pyarrow.parquet as pq
    from evaluate_ruler import metric
    from protocol import parquet

    historical = {r["id"]: r for r in shards("rate174") if r["mode"] == mode}
    old = {r["key"]: r for r in shards("fresh174") if r["mode"] == mode}
    labels = f.source(lb, ("answers", "all_classes"))
    result = {
        "mode": mode,
        "plan_sha256": DIGEST,
        "locks": locks,
        "lb": [],
        "ext": [],
        "rank": SHARD,
    }
    for i, row in enumerate(lb):
        item = read(TMP / f"lb-{i}.json")
        prev = historical[row["id"]]
        assert item["n"] == prev["n"] and prev["task"] == row["task"]
        x = labels[row["id"]]
        spec = {**row, "answers": x["answers"], "classes": x["all_classes"]}
        v = item.pop("timing")
        text = v.pop("text")

        def normal(t):
            return " ".join(t.casefold().split())

        refs = [normal(a) for a in x["answers"] if isinstance(a, str) and normal(a)]
        clean_text = normal(text)
        v["score"] = {
            "lb": float(f.score(spec, text)),
            "exact": int(clean_text in refs),
            "contains": int(any(a in clean_text for a in refs)),
        }
        item.update(
            id=row["id"],
            task=row["task"],
            lock=locks[name],
            peak=max(item.pop("encode_peak"), item.pop("decode_peak")),
            base=prev["base"],
            control=prev["control"],
            reference_job=prev["reference_job"],
            versions={"test": v},
        )
        result["lb"].append(item)
    assert sha(QFILE.read_bytes()) == QHASH
    tables = {
        b: pq.read_table(parquet(b), columns=["task", "answer"])
        for b in {r["bucket"] for _, group in ext for r in group}
        if b
    }
    tables[0] = pq.read_table(
        QFILE, columns=["article_id", "question_unique_id", "gold_label", "difficult"]
    )
    for i, (key, group) in enumerate(ext):
        item = read(TMP / f"ext-{i}.json")
        prev = old[key]
        assert item["n"] == prev["n"] and item["raw"] == prev["raw"]
        v = item.pop("timing")
        v["compress"] += v.pop("dump")
        v["restore"] += v.pop("load")
        item.update(key=key, bf16=prev["bf16"])
        item[name] = v
        assert (
            set(v["answers"])
            == set(item["bf16"]["answers"])
            == {r["id"] for r in group}
        )
        for row in group:
            ref = tables[row["bucket"]].slice(row["index"], 1).to_pylist()[0]
            a = v["answers"][row["id"]]
            text = a.pop("text")
            if row["bucket"]:
                assert row["task"] == ref["task"]
                a["score"] = metric(row["task"], text, ref["answer"])
            else:
                assert (
                    ref["question_unique_id"] == row["qid"]
                    and "q" + str(ref["article_id"]) == row["doc"]
                )
                letter = text.strip().casefold()
                a["invalid"] = letter not in list("abcd")
                a["score"] = float(letter == "abcd"[int(ref["gold_label"]) - 1])
                item.setdefault("hard", {})[row["id"]] = int(ref["difficult"])
        result["ext"].append(item)
    dest.mkdir(parents=True, exist_ok=True)
    result["elapsed"] = time.time() - float(os.environ["FAST_START"])
    save(dest / f"{SHARD}.json", result)
    print("graded", len(lb), len(ext), result["elapsed"])


if phase == "prepare":
    mixed.prepare(lb)
elif phase == "grade":
    grade()
else:
    assert phase in ("encode", "decode")
    run()
