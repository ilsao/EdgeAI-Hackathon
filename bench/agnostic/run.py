"""LongBench v1. Only article prefixes are opened in the compressor process."""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import ROOT, WORK, load_model, prefill, tokenizer
from evaluate import codec, score, seconds
from prompt_audit import complete, make_input
from razor_stack_masks import complete_masked

MANIFESTS = {
    "dev": ("manifest.json", "highrate_v1/1012881"),
    "A": ("highrate_v1/holdout.json", "highrate_v1/1013034"),
    "B": ("highrate_v1/confirm-set.json", "highrate_v1/1013376"),
    "C": ("highrate_v1/audit-set.json", "highrate_v1/1013212"),
    "D": ("kvzip_stack/fresh.json", "kvzip_stack/1014049"),
}
STAGE, SPLIT, *ARMS = sys.argv[1:]
JOB = os.environ["SLURM_ARRAY_JOB_ID"]
SHARD = int(os.environ["SLURM_ARRAY_TASK_ID"])
SHARDS = int(os.environ["SLURM_ARRAY_TASK_COUNT"])
TMP = Path(os.environ["SCRATCH_EVAL"])
DEST = WORK / "agnostic" / JOB
SPLITS = [SPLIT] if SPLIT in MANIFESTS else list(SPLIT)
FRESH = os.getenv("FRESH") == "1"


def rows():
    items = [
        dict(row, cohort=part)
        for part in SPLITS
        for row in json.loads((WORK / MANIFESTS[part][0]).read_text())
    ]
    if SPLIT == "dev":
        valid = set(json.loads((HERE / "dev-ids.json").read_text()))
        items = [x for x in items if x["id"] in valid]
        assert len(items) == 98
    if os.getenv("BALANCE") == "2":
        # Longest processing time first. Only lengths and task limits are used.
        cuts = {
            r["id"]: r["cut"]
            for part in SPLITS
            for p in (WORK / MANIFESTS[part][1]).glob("*.json")
            for r in json.loads(p.read_text())
        }

        def cost(row):
            n = cuts[row["id"]]
            return 0.016 * n + row["length"] - n + row["limit"] * 0.7

        loads = [0] * SHARDS
        batches = [[] for _ in range(SHARDS)]
        for row in sorted(items, key=cost, reverse=True):
            target = loads.index(min(loads))
            batches[target].append(row)
            loads[target] += cost(row)
        return batches[SHARD]
    if os.getenv("BALANCE") == "1":
        # Keep long-generation and long-suffix workloads spread across the GPUs.
        costs = [0] * SHARDS
        buckets = [[] for _ in range(SHARDS)]

        def estimate(x):
            long_input = x["task"] in ("lsht", "triviaqa", "samsum", "repobench-p")
            return x["limit"] + (400 if long_input else 50) + x["length"] / 70

        for item in sorted(items, key=estimate, reverse=True):
            target = costs.index(min(costs))
            buckets[target].append(item)
            costs[target] += estimate(item)
        return buckets[SHARD]
    return items[SHARD::SHARDS]


def prepare():
    tok = tokenizer()
    batch = rows()
    wanted = {x["id"] for x in batch}
    sources = {}
    for task in {x["task"] for x in batch}:
        with (WORK / "data" / (task + ".jsonl")).open() as f:
            for line in f:
                record = json.loads(line)
                if record["_id"] in wanted:
                    sources[record["_id"]] = record
    prefixes = []
    for i, row in enumerate(batch):
        ids, cut = make_input(tok, row, sources[row["id"]], "original_delayed")
        assert 4096 <= cut < len(ids) <= 16384
        prefixes.append(torch.tensor(ids[:cut]))
        torch.save((torch.tensor(ids[cut:]), row["limit"]), TMP / f"suffix-{i}")
    torch.save(prefixes, TMP / "prefixes")


def engine(name, model, tok):
    if name in ("pq4", "pq8"):
        asset = {"pq4": "pluspq_115", "pq8": "pq8_220"}[name]
        obj = codec(ROOT / "highrate/variants" / asset / "compress.py", 1, model, tok)
        obj.cfg["keep"] = {"pq4": 0.070, "pq8": 0.140}[name]
        return obj
    if name.startswith("scale"):
        obj = codec(
            ROOT / "highrate/submissions/agnostic100/compress.py", 1, model, tok
        )
        if "4" in name:
            params = torch.load(
                ROOT / "highrate/variants/pluspq_115/assets.pt",
                map_location="cpu",
                weights_only=True,
            )
            obj.params["pq4"] = params["book"].cuda()
        obj.digits = 1.0
        obj.groups = tuple(map(int, name[5:7]))
        if "d" in name:
            obj.digits = 2.5
        return obj
    return codec(ROOT / "highrate/submissions" / name / "compress.py", 1, model, tok)


def encode(model, tok):
    engines = {a: engine(a, model, tok) for a in ARMS}
    for i, prefix in enumerate(torch.load(TMP / "prefixes", weights_only=True)):
        n = len(prefix)
        ids = prefix[None].cuda()
        info = {"context_length": n, "input_ids": ids}
        torch.cuda.reset_peak_memory_stats()
        start = seconds()
        _, kv, q = prefill(model, ids, 32)
        meta = {
            "cut": n,
            "raw": sum(x.nbytes for p in kv for x in p),
            "pref": seconds() - start,
            "sha": hashlib.sha256(prefix.numpy().tobytes()).hexdigest(),
            "arms": {},
        }
        shared = None
        for name, obj in engines.items():
            start = seconds()
            if name in ("pq4", "pq8"):
                if shared is None:
                    shared = engines["pq4"].importance(kv, q, info)
                    replay = seconds() - start
                start = seconds()
                packet = obj.encode(kv, obj.choose(shared))
                extra = replay
            elif name.startswith("scale"):
                if shared is None:
                    shared = obj.importance(kv, q, info)
                    replay = seconds() - start
                start = seconds()
                packet = obj.pack(kv, shared, info)
                extra = replay
            else:
                packet = obj.compress(kv, q, info)
                extra = 0
            path = TMP / f"{i}-{name}"
            with path.open("wb") as f:
                torch.save(packet, f)
            item = {
                "enc": seconds() - start + extra,
                "bytes": path.stat().st_size,
                "peak": torch.cuda.max_memory_allocated(),
            }
            assert item["bytes"] < 2 * meta["raw"]
            assert not any(
                m._forward_hooks or m._forward_pre_hooks for m in model.modules()
            )
            meta["arms"][name] = item
            del packet
        print("encoded", i, n, meta["arms"])
        (TMP / f"meta-{i}").write_text(json.dumps(meta))
        del kv, q, shared


def decode(model, tok):
    engines = {a: engine(a, None, None) for a in ARMS}
    results = []
    for i, prefix in enumerate(torch.load(TMP / "prefixes", weights_only=True)):
        meta = json.loads((TMP / f"meta-{i}").read_text())
        assert hashlib.sha256(prefix.numpy().tobytes()).hexdigest() == meta["sha"]
        cut = len(prefix)
        waiting = {}
        for name, obj in engines.items():
            torch.cuda.reset_peak_memory_stats()
            start = seconds()
            with (TMP / f"{i}-{name}").open("rb") as f:
                packet = torch.load(f, map_location="cpu", weights_only=True)
            layers = obj.decompress(packet)
            item = meta["arms"][name]
            item["dec"] = seconds() - start
            assert len(layers) == 36
            for layer in layers:
                k, v = layer[:2]
                assert k.dtype == v.dtype == torch.bfloat16
                assert (
                    k.shape == v.shape == (1, 8, k.size(2), 128)
                    and 1 <= k.size(2) <= cut
                )
                if len(layer) == 3:
                    assert (
                        layer[2].shape == k.shape[:3] and layer[2].dtype == torch.bool
                    )
            waiting[name] = layers
            item["peak"] = max(item["peak"], torch.cuda.max_memory_allocated())
            del packet, layers
        # Every candidate has been reconstructed before this row's suffix is read.
        suffix, limit = torch.load(TMP / f"suffix-{i}", weights_only=True)
        ids = torch.cat((prefix, suffix))[None].cuda()
        for name, item in meta["arms"].items():
            torch.cuda.reset_peak_memory_stats()
            start = seconds()
            pred = complete_masked(model, tok, waiting.pop(name), ids, cut, limit)
            item["seconds"] = (
                meta["pref"] + item["enc"] + item["dec"] + seconds() - start
            )
            item["peak"] = max(item["peak"], torch.cuda.max_memory_allocated())
            item["pred"] = pred
        if FRESH:
            _, full, _ = prefill(model, ids[:, :cut], 32)
            meta["reference"] = complete(model, tok, full, ids, cut, limit)
            del full
        print("decoded", i)
        results.append(meta)
    (TMP / "outputs").write_text(json.dumps(results, ensure_ascii=False))


def grade():
    refs = {
        r["id"]: r
        for part in SPLITS
        for p in (WORK / MANIFESTS[part][1]).glob("*.json")
        for r in json.loads(p.read_text())
    }
    results = json.loads((TMP / "outputs").read_text())
    for row, meta in zip(rows(), results, strict=True):
        ref = refs[row["id"]]
        assert (ref["raw"], ref["cut"]) == (meta["raw"], meta["cut"])
        base = score(row, meta["reference"]) if FRESH else ref["ref_score"]
        meta.update(
            id=row["id"],
            task=row["task"],
            ref=base,
            historic=ref["ref_score"],
            split=row["cohort"],
        )
        for item in meta["arms"].values():
            item["score"] = score(row, item["pred"])
        print(row["task"], base, [item["score"] for item in meta["arms"].values()])
    DEST.mkdir(exist_ok=True, parents=True)
    (DEST / f"{SHARD}.json").write_text(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    if STAGE == "prepare":
        prepare()
    elif STAGE == "score":
        grade()
    else:
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        )
        model, tok = load_model(), tokenizer()
        with torch.inference_mode():
            {"encode": encode, "decode": decode}[STAGE](model, tok)
