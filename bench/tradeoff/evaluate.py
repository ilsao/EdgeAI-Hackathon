"""Run one fixed validation shard in four separate processes, in command order."""

import importlib.util
import os
import sys
import time

import torch
from validation import BENCH, REFERENCE, SUBMISSIONS, directory, locked, read, save

# Load the original benchmark modules before importing trial and its evaluate helper.
sys.path.insert(0, str(BENCH / "fresh174"))
from settings import JOB, QFILE, QHASH, SHARD, TMP, norm, sha
from trial import cases, clean, context, predict

sys.path.insert(0, str(BENCH / "mixed"))
import experiment as mixed
from experiment import f, generate

phase, mode, name = sys.argv[1:]
folder, rows, locks = locked(name)
dest = directory(name, JOB, mode)
assignment = read(REFERENCE / "balance.json")[mode]["assignment"]
lb = [r for r in mixed.manifest("validation") if assignment["lb"][r["id"]] == SHARD]
ext = [
    (key, group)
    for m, key, group in cases(rows)
    if m == mode and assignment["ext"][key] == SHARD
]
f.batch = lambda: lb
run = dict(job=JOB, rank=SHARD, mode=mode, locks=locks)
length = "cut" if mode == "delayed" else "length"


def items(encoding):
    prefixes = torch.load(TMP / "prefixes", weights_only=True)
    for i, (row, p) in enumerate(zip(lb, prefixes, strict=True)):
        s, limit = torch.load(TMP / f"suffix{i}", weights_only=True)
        assert (
            limit == row["limit"]
            and mixed.digest(p.tolist()) == row["prefix_hash"]
            and mixed.digest(s.tolist()) == row["suffix_hash"]
        )
        tokens = p if encoding and mode == "delayed" else torch.cat([p, s])
        yield "lb", row["id"], row[length], tokens[None].cuda(), row
    for key, group in ext:
        ids = context(folder, group[0], mode) if encoding else None
        yield "ext", key, group[0][length], ids, group


def visible_count(layers, n):
    """Count visible KV head-positions before the prompt-mode last-token replay."""
    assert len(layers) == 36
    masks = []
    for part in layers:
        assert len(part) in (2, 3)
        k, v = part[:2]
        assert k.shape == v.shape == (1, 8, n, 128)
        assert k.dtype == v.dtype == torch.bfloat16
        if len(part) == 3:
            m = part[2]
            assert m.shape == (1, 8, n) and m.dtype == torch.bool
            masks.append(m.sum())
    visible = int(torch.stack(masks).sum()) if masks else 0
    return visible + (36 - len(masks)) * 8 * n


def encode(model, obj, ids, n, path):
    assert ids.numel() == n
    t = f.seconds()
    window = getattr(obj, "query_window", 64)
    _, kv, q = f.prefill(model, ids, window if window > 0 else n)
    a = f.seconds()
    blob = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
    b = f.seconds()
    with path.open("wb") as out:
        torch.save(blob, out)
    c = f.seconds()
    raw = sum(x.nbytes for pair in kv for x in pair)
    size = path.stat().st_size
    assert raw == 147456 * n and 0 < size <= 2 * raw
    if blob[2] and isinstance(blob[0][0], int):
        _, counts, _, _, summary = blob[0]
        actions = dict(mixed=counts.sum(0).tolist(), merged=288 * summary[0][0].size(1))
    else:
        wire = blob[0]
        actions = dict(pq=sum(map(sum, wire[0])), direct=blob[2])
    return dict(
        n=n, raw=raw, size=size, pre=a - t, compress=b - a, dump=c - b, actions=actions
    )


def decode(model, tok, obj, suite, ids, info, record, path):
    n = record["n"]
    assert record["size"] == path.stat().st_size
    t = f.seconds()
    with path.open("rb") as src:
        blob = torch.load(src, map_location="cpu", weights_only=True)
    a = f.seconds()
    layers = obj.decompress(blob)
    b = f.seconds()
    del blob
    record.update(load=a - t, restore=b - a, visible=visible_count(layers, n))
    # Both paths preserve the original sequence coordinates. complete_batched
    # applies the per-head masks to both the prompt suffix and generated tokens.
    if suite == "lb":
        assert ids.numel() == info["length"]
        start = f.seconds()
        text = generate(model, tok, layers, ids, n, info["limit"], mode)
        record["answers"] = {info["id"]: dict(text=text, decode=f.seconds() - start)}
    else:
        record["answers"] = predict(folder, model, tok, layers, info, n, mode)


@torch.inference_mode()
def compute():
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    stamp = clean(model)
    # The legacy f.codec helper overrides the submitted retention fraction.
    spec = importlib.util.spec_from_file_location(
        "submission", SUBMISSIONS / name / "compress.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    obj = module.KVCompressor(model, tok)
    assert clean(model) == stamp
    for suite, key, n, ids, info in items(phase == "encode"):
        torch.cuda.reset_peak_memory_stats()
        path = TMP / f"{suite}-{key}.pt"
        meta = path.with_suffix(".json")
        start = f.seconds()
        if phase == "encode":
            record = encode(model, obj, ids, n, path)
            record.update(suite=suite, key=key)
        else:
            record = read(meta)
            assert (record["suite"], record["key"], record["n"]) == (suite, key, n)
            decode(model, tok, obj, suite, ids, info, record, path)
        record[phase + "_peak"] = torch.cuda.max_memory_allocated()
        assert clean(model) == stamp
        save(meta, record)
        print(phase, suite, key, n, round(f.seconds() - start, 3), flush=True)


def grade():
    import pyarrow.parquet as pq
    from evaluate_ruler import metric
    from protocol import parquet

    packets = []
    labels = f.source(lb, ("answers", "all_classes"))
    for row in lb:
        key = row["id"]
        packet = read(TMP / f"lb-{key}.json")
        answer = packet["answers"][key]
        text = answer.pop("text")
        gold = labels[key]
        spec = {**row, "answers": gold["answers"], "classes": gold["all_classes"]}
        refs = [norm(x) for x in gold["answers"] if isinstance(x, str) and norm(x)]
        normal = norm(text)
        answer.update(
            score=float(f.score(spec, text)),
            contains=int(any(x in normal for x in refs)),
            exact=int(normal in refs),
        )
        packets.append(packet)

    assert sha(QFILE.read_bytes()) == QHASH
    tables = {
        b: pq.read_table(parquet(b), columns=["task", "answer"])
        for b in {r["bucket"] for _, group in ext for r in group}
        if b
    }
    tables[0] = pq.read_table(
        QFILE, columns=["article_id", "question_unique_id", "gold_label"]
    )
    for key, group in ext:
        packet = read(TMP / f"ext-{key}.json")
        assert set(packet["answers"]) == {r["id"] for r in group}
        for row in group:
            ref = tables[row["bucket"]].slice(row["index"], 1).to_pylist()[0]
            answer = packet["answers"][row["id"]]
            text = answer.pop("text")
            if row["bucket"]:
                assert row["task"] == ref["task"]
                answer["score"] = metric(row["task"], text, ref["answer"])
            else:
                assert ref["question_unique_id"] == row["qid"]
                assert "q" + str(ref["article_id"]) == row["doc"]
                letter = text.strip().casefold()
                answer["invalid"] = letter not in {"a", "b", "c", "d"}
                answer["score"] = float(letter == "abcd"[int(ref["gold_label"]) - 1])
        packets.append(packet)
    elapsed = time.time() - float(os.environ["FAST_START"])
    save(dest / f"{SHARD}.json", dict(**run, elapsed=elapsed, packets=packets))
    print("graded", len(lb), len(ext), elapsed, locks["submission"])


seal = TMP / "tradeoff-lock.json"
if phase == "prepare":
    save(seal, run)
    mixed.prepare(lb)
else:
    assert read(seal) == run, "Submission, inputs or evaluator changed between phases"
    if phase == "grade":
        grade()
    else:
        assert phase in ("encode", "decode")
        compute()
