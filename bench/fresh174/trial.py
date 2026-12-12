"""Paired test. Run each stage in its own process via job.sbatch."""

import json
import struct
import sys
from collections import defaultdict

import torch
from common import load_model, prefill, tokenizer
from continuation import complete_batched
from evaluate import codec, seconds
from settings import HERE, JOB, QFILE, QHASH, ROOT, SHARD, STORE, TMP, read, sha, verify


def inputs(folder, r, part):
    key = r["doc"] if part == "prefix" else r["id"]
    data = (folder / f"{key}.{part}").read_bytes()
    assert sha(data) == r[part + "_sha256"]
    n = r["cut"] if part == "prefix" else r["length"] - r["cut"]
    return torch.tensor(struct.unpack(f"<{n}I", data), device="cuda")[None]


def context(folder, r, mode):
    prefix = inputs(folder, r, "prefix")
    if mode == "delayed":
        return prefix
    return torch.cat((prefix, inputs(folder, r, "suffix")), dim=1)


def clean(model):
    assert all(not (m._forward_hooks or m._forward_pre_hooks) for m in model.modules())
    return [w._version for w in model.parameters()]


def cases(rows):
    groups = defaultdict(list)
    for r in rows:
        assert 4096 <= r["cut"] < r["length"] <= 16384
        groups[r["doc"]].append(r)
    for key, g in groups.items():
        assert len({r["prefix_sha256"] for r in g}) == 1
        yield "delayed", key, g
    for r in rows:
        if r["task"] == "quality":
            yield "prompt", r["id"], [r]


def encode(folder, model, objects, mode, group, stem):
    ids = context(folder, group[0], mode)
    n = ids.size(1)
    t = seconds()
    _, kv, q = prefill(model, ids, 32)
    item = {
        "pre": seconds() - t,
        "raw": sum(x.nbytes for pair in kv for x in pair),
        "n": n,
    }
    assert item["raw"] == 147456 * n
    for name, obj in objects.items():
        packet = TMP / f"{stem}_{name}.pt"
        t = seconds()
        blob = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
        with packet.open("wb") as f:
            torch.save(blob, f)
        item[name] = {"compress": seconds() - t, "size": packet.stat().st_size}
        assert 0 < item[name]["size"] <= 2 * item["raw"]
        del blob
    return item


def predict(folder, model, tok, layers, group, n, mode):
    assert len(layers) == 36
    for part in layers:
        k, v = part[:2]
        assert k.shape == v.shape == (1, 8, n, 128)
        assert k.dtype == v.dtype == torch.bfloat16
        if len(part) == 3:
            assert part[2].shape == k.shape[:-1] and part[2].dtype == torch.bool
    cut = n
    if mode == "prompt":
        cut = n - 1
        layers = [tuple(x[:, :, :cut] for x in part) for part in layers]
    answers = {}
    for r in group:
        suffix = inputs(folder, r, "suffix")
        ids = torch.nn.functional.pad(
            suffix if mode == "delayed" else suffix[:, -1:], (cut, 0)
        )
        assert ids.shape == (1, r["length"])
        t = seconds()
        # Each call creates a fresh DynamicCache. No question carries into the next one.
        text = complete_batched(model, tok, layers, ids, cut, r["limit"])
        answers[r["id"]] = {"text": text, "decode": seconds() - t}
    return answers


def decode(folder, model, tok, objects, mode, group, stem, item):
    n = item["n"]
    for name, obj in objects.items():
        packet = TMP / f"{stem}_{name}.pt"
        assert packet.stat().st_size == item[name]["size"]
        t = seconds()
        with packet.open("rb") as f:
            blob = torch.load(f, map_location="cpu", weights_only=True)
        layers = obj.decompress(blob)
        item[name]["restore"] = seconds() - t
        del blob
        item[name]["answers"] = predict(folder, model, tok, layers, group, n, mode)
        del layers
    # Retrieve original input tokens only after both reconstructed generations.
    ids = context(folder, group[0], mode)
    _, layers, _q = prefill(model, ids, 32)
    item["bf16"] = {"answers": predict(folder, model, tok, layers, group, n, mode)}


@torch.inference_mode()
def run(folder, rows, locks, stage):
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = load_model(), tokenizer()
    stamp = clean(model)
    enc = stage == "encode"
    objects = {
        name: codec(
            ROOT / "highrate/submissions" / name / "compress.py",
            1,
            model if enc else None,
            tok if enc else None,
        )
        for name in locks
    }
    assert all(obj.query_window == 32 for obj in objects.values())
    assert stamp == clean(model)
    for mode, key, group in cases(rows):
        stem = f"{mode}_{key}"
        path = TMP / f"{stem}.json"
        torch.cuda.reset_peak_memory_stats()
        if enc:
            item = encode(folder, model, objects, mode, group, stem)
        else:
            item = read(path)
            decode(folder, model, tok, objects, mode, group, stem, item)
        item[stage + "_peak"] = torch.cuda.max_memory_allocated()
        assert stamp == clean(model)
        path.write_text(json.dumps(item))
        print(stage, stem, item["n"])


def grade(rows, digest, locks):
    items = []
    for mode, key, group in cases(rows):
        item = read(TMP / f"{mode}_{key}.json")
        item.update(mode=mode, key=key)
        for name in [*locks, "bf16"]:
            assert set(item[name]["answers"]) == {r["id"] for r in group}
            assert all("text" in a for a in item[name]["answers"].values())
        items.append(item)
    import pyarrow.parquet as pq
    from evaluate_ruler import metric
    from protocol import parquet

    assert sha(QFILE.read_bytes()) == QHASH
    tables = {
        b: pq.read_table(parquet(b), columns=["task", "answer"])
        for b in {r["bucket"] for r in rows}
        if b
    }
    tables[0] = pq.read_table(
        QFILE, columns=["article_id", "question_unique_id", "gold_label", "difficult"]
    )
    for item, (_, _, group) in zip(items, cases(rows), strict=True):
        for r in group:
            ref = tables[r["bucket"]].slice(r["index"], 1).to_pylist()[0]
            if not r["bucket"]:
                assert (
                    ref["question_unique_id"] == r["qid"]
                    and "q" + str(ref["article_id"]) == r["doc"]
                )
                gold = int(ref["gold_label"])
                assert 1 <= gold <= 4
                hard = int(ref["difficult"])
                assert hard in (0, 1)
                item.setdefault("hard", {})[r["id"]] = hard
            else:
                assert r["task"] == ref["task"]
            for name in [*locks, "bf16"]:
                answer = item[name]["answers"][r["id"]]
                pred = answer.pop("text")
                if r["bucket"]:
                    answer["score"] = metric(r["task"], pred, ref["answer"])
                else:
                    value = pred.strip().casefold()
                    answer["invalid"] = value not in {"a", "b", "c", "d"}
                    answer["score"] = float(value == "abcd"[gold - 1])
    path = STORE / JOB
    path.mkdir(exist_ok=True)
    with (path / f"{SHARD}.json").open("x") as f:
        json.dump({"plan_sha256": digest, "models": locks, "items": items}, f)
    print("graded", len(items), digest)


def main():
    stage, plan = sys.argv[1:]
    folder = STORE / plan
    data = (folder / "plan.json").read_bytes()
    assert data == (HERE / "results/plan.json").read_bytes()
    manifest = json.loads(data)
    locks = verify()
    assert manifest["models"] == locks
    rows = [r for r in manifest["rows"] if r["shard"] == SHARD]
    assert rows
    if stage in {"encode", "decode"}:
        run(folder, rows, locks, stage)
    else:
        assert stage == "grade"
        grade(rows, sha(data), locks)


if __name__ == "__main__":
    main()
