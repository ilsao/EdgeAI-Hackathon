"""One-shot, delayed-query holdout. Do not read or score old predictions."""

import hashlib
import json
import os
import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import OFFICIAL, ROOT, WORK, load_model, prefill, tokenizer
from evaluate import codec, score, seconds
from prompt_audit import COMPACT_TASKS, complete
from razor_stack_masks import complete_masked

profile = os.getenv("KV_PROFILE", "transfer")
cohorts = {
    "transfer": (240, 11740631),
    "distill": (320, 38771621),
    "latent": (320, 109030981),
    "spectral": (480, 552612477),
    "broad": (640, 891203452),
    "broad100": (640, 891203452),
    "blend": (640, 891203452),
    "blend100": (640, 891203452),
}
size, seed = cohorts[profile]
pair_name = {
    "broad": "broad",
    "broad100": "broad",
    "blend": "blend",
    "blend100": "blend",
}.get(profile)
DISTILL = profile != "transfer"
store = WORK / profile
submission = ROOT / "highrate/submissions" / profile
if DISTILL:
    sys.path.insert(0, str(HERE.parent / "distill"))
    from continuation import complete_batched
job = os.environ["SLURM_ARRAY_JOB_ID"]
shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
tmp = Path(os.environ["SCRATCH_EVAL"])
lock = json.loads((HERE.parent / profile / "freeze.json").read_text())
for name, digest in lock.items():
    assert hashlib.sha256((submission / name).read_bytes()).hexdigest() == digest


def context_hash(x):
    return hashlib.sha256(" ".join(x["context"].split()).encode()).hexdigest()


def delayed(tok, task, source):
    # Freeze prefix tokenization independently of any question or task text.
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": "CONTENT"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    header, end = rendered.split("CONTENT")
    prefix = tok.encode(header + source["context"], add_special_tokens=False)
    request = COMPACT_TASKS[task]
    if task == "repobench-p":
        suffix = source["input"] + "\n\n" + request
    else:
        suffix = "\n\n" + request
        if source["input"]:
            suffix += "\n\n" + source["input"]
    return prefix + tok.encode(suffix + end, add_special_tokens=False), len(prefix)


def plan():
    files = [
        "manifest.json",
        "highrate_v1/holdout.json",
        "highrate_v1/confirm-set.json",
        "highrate_v1/audit-set.json",
        "kvzip_stack/fresh.json",
    ]
    prior = [
        (x["id"], x["task"])
        for file in files
        for x in json.loads((WORK / file).read_text())
    ]
    used = {i for i, t in prior}
    assert len(used) == 500
    if DISTILL:
        earlier = WORK / "transfer" / os.getenv("FIRST_PLAN", "1017138") / "plan.json"
        used.update(r["id"] for r in json.loads(earlier.read_text())["rows"])
        assert len(used) == 740
    if profile in {"latent", "spectral", "broad", "broad100", "blend", "blend100"}:
        previous = WORK / "distill" / os.getenv("SECOND_PLAN", "1017432") / "plan.json"
        used.update(r["id"] for r in json.loads(previous.read_text())["rows"])
        assert len(used) == 1060
    if profile in {"spectral", "broad", "broad100", "blend", "blend100"}:
        latest = WORK / "latent" / os.getenv("THIRD_PLAN", "1017940") / "plan.json"
        used.update(r["id"] for r in json.loads(latest.read_text())["rows"])
        assert len(used) == 1380
    if pair_name:
        assert profile == pair_name, "One plan is shared across both budgets"
        fourth = WORK / "spectral" / os.getenv("FOURTH_PLAN", "1018303") / "plan.json"
        used.update(r["id"] for r in json.loads(fourth.read_text())["rows"])
        assert len(used) == 1860
        gate = json.loads((HERE.parent / pair_name / "results/checks.json").read_text())
        assert gate["pass"] and gate["sha256"][pair_name] == lock
    tasks = sorted({t for i, t in prior})
    tok = tokenizer()
    limits = json.loads((OFFICIAL / "config/dataset2maxlen.json").read_text())
    data = {}
    for task in tasks:
        rows = []
        with (WORK / "data" / (task + ".jsonl")).open() as f:
            for line in f:
                x = json.loads(line)
                rows.append({k: x[k] for k in ("context", "_id", "input")})
        data[task] = rows
    seen = {
        context_hash(x) for group in data.values() for x in group if x["_id"] in used
    }
    rng = random.Random(seed)
    for group in data.values():
        rng.shuffle(group)
    order = []
    while len(order) < size:
        if profile in {
            "spectral",
            "broad",
            "broad100",
            "blend",
            "blend100",
        } and not any(data.values()):
            assert len(order) > 0
            break
        assert any(data.values()), "Not enough distinct articles"
        for task in tasks:
            while data[task] and len(order) < size:
                x = data[task].pop()
                h = context_hash(x)
                if h in seen or x["_id"] in used:
                    continue
                r = {
                    "id": x["_id"],
                    "task": task,
                    "limit": limits[task],
                    "context_sha256": h,
                }
                mode = "delayed"
                ids, cut = delayed(tok, task, x)
                if not 4096 <= cut < len(ids) <= 16384:
                    continue
                seen.add(h)
                used.add(r["id"])
                r.update(length=len(ids), cut=cut, mode=mode)
                order.append(r)
                break

    def cost(row):
        return 0.016 * row["cut"] + row["length"] - row["cut"] + row["limit"] * 0.70

    loads = [0.0] * 16
    for row in sorted(order, key=cost, reverse=True):
        idx = loads.index(min(loads))
        row["shard"] = idx
        loads[idx] += cost(row)
    folder = store / job
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "plan.json").write_text(
        json.dumps({"lock": lock, "rows": order}, indent=2)
    )
    if pair_name:
        peer_name = pair_name + "100"
        other = WORK / peer_name / job
        other.mkdir(exist_ok=True, parents=True)
        peer = json.loads((HERE.parent / peer_name / "freeze.json").read_text())
        assert peer == gate["sha256"][peer_name]
        (other / "plan.json").write_text(
            json.dumps({"lock": peer, "rows": order}, indent=2)
        )
    print("frozen", len(order), "contexts", len({r["task"] for r in order}), "tasks")


def batch():
    manifest = json.loads((store / sys.argv[2] / "plan.json").read_text())
    assert manifest["lock"] == lock
    return [r for r in manifest["rows"] if r["shard"] == shard]


def source(rows, fields):
    out = {}
    wanted = {r["id"] for r in rows}
    for task in sorted({r["task"] for r in rows}):
        with (WORK / "data" / (task + ".jsonl")).open() as f:
            for line in f:
                x = json.loads(line)
                if x["_id"] in wanted:
                    out[x["_id"]] = {k: x.get(k) for k in fields}
    return out


def prepare():
    rows = batch()
    sources = source(rows, ("context", "input"))
    tok = tokenizer()
    prefixes = []
    for i, r in enumerate(rows):
        x = sources[r["id"]]
        assert context_hash(x) == r["context_sha256"]
        ids, cut = delayed(tok, r["task"], x)
        assert len(ids) == r["length"] and cut == r["cut"]
        prefixes.append(torch.tensor(ids[:cut]))
        torch.save((torch.tensor(ids[cut:]), r["limit"]), tmp / f"suffix{i}")
    torch.save(prefixes, tmp / "prefixes")


def hooks(model):
    return any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


@torch.inference_mode()
def compute(encode):
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    # Load outside inference mode to retain parameter version counters.
    with torch.inference_mode(False):
        model, tok = load_model(), tokenizer()
    obj = codec(
        submission / "compress.py",
        1,
        model if encode else None,
        tok if encode else None,
    )
    stamp = [w._version for w in model.parameters()]
    for i, prefix in enumerate(torch.load(tmp / "prefixes", weights_only=True)):
        n = len(prefix)
        path = tmp / f"packet{i}"
        meta = tmp / f"meta{i}"
        torch.cuda.reset_peak_memory_stats()
        if encode:
            ids = prefix[None].cuda()
            start = seconds()
            _, kv, q = prefill(model, ids, obj.query_window)
            blob = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
            with path.open("wb") as f:
                torch.save(blob, f)
            item = {
                "enc": seconds() - start,
                "raw": sum(x.nbytes for pair in kv for x in pair),
                "size": path.stat().st_size,
                "peak": torch.cuda.max_memory_allocated(),
                "cut": n,
            }
            assert item["size"] < 2 * item["raw"]
            del blob, kv, q
        else:
            item = json.loads(meta.read_text())
            start = seconds()
            with path.open("rb") as f:
                blob = torch.load(f, map_location="cpu", weights_only=True)
            layers = obj.decompress(blob)
            item["restore"] = seconds() - start
            assert len(layers) == 36
            for k, v, m in layers:
                assert (
                    k.shape == v.shape == (1, 8, k.size(2), 128) and 0 < k.size(2) <= n
                )
                assert (
                    k.dtype == v.dtype == torch.bfloat16
                    and m.dtype == torch.bool
                    and m.shape == k.shape[:-1]
                )
            del blob, k, v, m
            suffix, limit = torch.load(tmp / f"suffix{i}", weights_only=True)
            ids = torch.cat([prefix, suffix])[None].cuda()
            start = seconds()
            compressed_decode = complete_batched if DISTILL else complete_masked
            item["pred"] = compressed_decode(model, tok, layers, ids, n, limit)
            item["seconds"] = item["enc"] + item["restore"] + seconds() - start
            item["peak"] = max(item["peak"], torch.cuda.max_memory_allocated())
            del layers
            _, full, _ = prefill(model, ids[:, :n], obj.query_window)
            baseline_decode = complete_batched if DISTILL else complete
            item["base"] = baseline_decode(model, tok, full, ids, n, limit)
            del full
        assert not hooks(model) and stamp == [w._version for w in model.parameters()]
        meta.write_text(json.dumps(item))
        print("encoded" if encode else "decoded", i, n, flush=True)


def grade():
    rows = batch()
    labels = source(rows, ("answers", "all_classes"))
    for i, r in enumerate(rows):
        m = json.loads((tmp / f"meta{i}").read_text())
        assert r["cut"] == m["cut"]
        x = labels[r["id"]]
        ref = dict(**r, answers=x["answers"], classes=x["all_classes"])
        for field in ("base", "pred"):
            m[field] = score(ref, m[field])
        r.update(m)
    (store / job).mkdir(exist_ok=True, parents=True)
    (store / job / f"{shard}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    {
        "plan": plan,
        "prepare": prepare,
        "encode": lambda: compute(True),
        "decode": lambda: compute(False),
        "grade": grade,
    }[sys.argv[1]]()
