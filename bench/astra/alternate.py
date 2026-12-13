"""Full-prompt decoder compatibility diagnostics for the resident stats worker.

Use op=alternate, split=lb or dev, names=[...], and optionally stop=1 for
a smoke check. LB defaults to the six original 32-token tasks (60/156).
Use short_only=false for all 156, or kinds=[...] for an explicit subset.
Each row uses a single prefill and one serialized packet per candidate.

This is a same-process diagnostic. The independent decoder instance has no
model. Only the existing formal harness tests isolation across processes.
"""

from collections import Counter
from contextlib import ExitStack
import hashlib
import io
import os
from pathlib import Path
import random
import time

from config import BENCH, DATA, FILES, read, save, sha
from dispatch import POOL
from metrics import _summary as metric_summary, per_answer


BASE = "bf16"
LB_PLAN = BENCH / "v13/results/lb-plan.json"
LB_HASH = "1ebefc12e6d24c6b5aa0054ad4ccf50c6be9d5ec754d3c947a9f953a084ef2f3"
MODES = {
    "replay": "Drop final KV and mask slot, then replay the last prompt ID at S-1.",
    "prefill": "Keep S slots and use the original full-prefill argmax as token one.",
    "duplicate": "Keep S slots and append a replay of the final prompt ID at S-1.",
}
WINDOWS = (16, 32)
HERE = Path(__file__).resolve()


def locked(names):
    files = {}
    for name in names:
        assert name.isidentifier()
        folder = FILES / name
        assert (folder / "compress.py").stat().st_size <= 2**20
        assert (folder / "assets.pt").stat().st_size <= 100 * 2**20
        files[name] = {f: sha(folder / f) for f in ("compress.py", "assets.pt")}
        if name == "v13_r180":
            assert files[name] == read(BENCH / "v13/v13_r180.json")
    return files


def clean(model):
    assert all(not (m._forward_hooks or m._forward_pre_hooks) for m in model.modules())
    return [p._version for p in model.parameters()]


def selection(task):
    split = task.get("split", "lb")
    if split == "lb":
        root, path, digest = DATA / "dx-lb", LB_PLAN, LB_HASH
        assert sha(path) == digest
        plan = read(path)
        rows = plan["rows"]
        assert len(rows) == plan["n"] == 156
        origin = dict(
            seed=plan["seed"], tasks=plan["tasks"], source=plan["source"],
            procedure="bench/v13/lbplan.py shuffles each task with seed + task, "
                      "excludes prior fixed dev/validation IDs and repeated contexts, "
                      "takes up to ten entries with 4096 <= cut < n <= 16000.",
        )
    elif split == "dev":
        root, path = DATA / "dev", DATA / "dev/plan.json"
        digest = read(BENCH / "oj_proxy/results/manifest.json")["splits"][split]["sha"]
        assert sha(path) == digest
        rows = read(path)
        origin = dict(procedure="Fixed OJ proxy development split only.")
    else:
        raise ValueError("Use the dev or lb split")

    def kind(r):
        return r.get("kind", r.get("task"))

    assert len(rows) == len({r["id"] for r in rows})
    assert all(4096 <= r["cut"] < r["n"] <= 16384 and r["limit"] > 0 for r in rows)
    origin.update(count=len(rows), ordered_ids=[r["id"] for r in rows])
    seed = task.get("seed", 41845)
    random.Random(seed).shuffle(rows)
    kinds = sorted(set(task.get("kinds") or []))
    short = split == "lb" and not kinds and task.get("short_only", True)
    if kinds:
        rows = [r for r in rows if kind(r) in kinds]
    elif short:
        rows = [r for r in rows if r["limit"] <= 32]
        assert len(rows) == 60
    start, stop = task.get("start", 0), task.get("stop")
    rows = rows[start:stop]
    assert rows and 0 <= task["part"] < task["parts"]
    meta = dict(split=split, plan=digest, original=origin, shuffle_seed=seed,
                short_only=short, kinds=kinds, start=start, stop=stop,
                selected=[r["id"] for r in rows], counts=dict(Counter(map(kind, rows))))
    return root, rows[task["part"]::task["parts"]], meta


def _branch(name, packet):
    if packet[0] == "direct":
        return "merged" if packet[1][1] is None else "joint"
    if packet[0] in ("extended", "raw"):
        return packet[0]
    if name == "v13_r180":
        return "online_fit" if packet[1] is not None else "shared"
    return "dense"


def _clock():
    import torch
    torch.cuda.synchronize()
    return time.perf_counter()


def _verify(layers, n):
    import torch
    assert len(layers) == 36
    checks, counts = [], []
    for layer in layers:
        assert len(layer) in (2, 3)
        k, v = layer[:2]
        assert k.shape == v.shape == (1, 8, n, 128)
        assert k.dtype == v.dtype == torch.bfloat16
        checks.extend((k.isfinite().all(), v.isfinite().all()))
        if len(layer) == 3:
            mask = layer[2]
            assert mask.dtype == torch.bool and mask.shape == k.shape[:3]
            checks.append(mask[:, :, :-1].any(-1).all())
            counts.append(mask.sum())
        else:
            counts.append(k.new_tensor(8 * n, dtype=torch.long))
    assert torch.stack(checks).all()
    return int(torch.stack(counts).sum())


def _prefill_seeded(model, layers, first, n, limit, stops):
    """Identical continuation masks to complete_batched, with no prompt replay."""
    import torch
    from common import generate

    with ExitStack() as stack:
        for layer, part in zip(model.model.layers, layers, strict=True):
            mask = part[2] if len(part) == 3 else torch.ones(
                part[0].shape[:-1], dtype=torch.bool, device=part[0].device
            )
            visible = torch.nn.functional.pad(mask, (0, limit), value=True)
            visible = visible.repeat_interleave(4, dim=1).unsqueeze(2)

            def apply_mask(module, args, kwargs, *, visible=visible):
                past = kwargs["past_key_values"].get_seq_length(module.layer_idx)
                assert kwargs["hidden_states"].size(1) == 1
                kwargs["attention_mask"] = visible[..., :past + 1]
                return args, kwargs

            handle = layer.self_attn.register_forward_pre_hook(apply_mask, with_kwargs=True)
            stack.callback(handle.remove)
        return generate(model, [part[:2] for part in layers], first, n, limit, stops)


def _decode(model, tok, layers, x, first, limit):
    import torch
    from continuation import complete_batched

    n = x.size(1)
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
    result = {}
    for mode in MODES:
        torch.cuda.reset_peak_memory_stats()
        start = _clock()
        if mode == "prefill":
            tokens = _prefill_seeded(model, layers, first, n, limit, stops)
            assert tokens[0] == first
        else:
            # Both calls pass exactly one suffix ID. In duplicate the cache
            # grows to S+1 while the next generated token still uses RoPE S.
            prefix = ([tuple(t[:, :, :-1] for t in row) for row in layers]
                      if mode == "replay" else layers)
            observed = []

            def observe(module, args, output):
                observed.append(output.logits[0, -1].argmax())

            with model.register_forward_hook(observe):
                text = complete_batched(model, tok, prefix, x, n - 1, limit)
            tokens = torch.stack(observed).tolist()
            assert tok.decode(tokens, skip_special_tokens=True) == text
        elapsed = _clock() - start
        assert 1 <= len(tokens) <= limit and (tokens[-1] in stops or len(tokens) == limit)
        assert all(t not in stops for t in tokens[:-1])
        result[mode] = dict(tokens=tokens, eos=tokens[-1] in stops, seconds=elapsed,
                            peak=torch.cuda.max_memory_allocated())
    return result


def _one(model, tok, codecs, root, row, stamp):
    import torch
    from teacher import ids
    from upstream import prefill

    x = ids(row, False, root)
    n = row["n"]
    limit = min(row["limit"], max(WINDOWS))
    assert x.size(1) == n
    torch.cuda.reset_peak_memory_stats()
    start = _clock()
    kv, q, logits = prefill(model, x, None, 32)
    first = int(logits.argmax())
    pre = _clock() - start
    raw = sum(t.nbytes for pair in kv for t in pair)
    assert raw == 147456 * n and clean(model) == stamp
    cost, packets = {}, {}
    for name, (encoder, _) in codecs.items():
        torch.cuda.reset_peak_memory_stats()
        start = _clock()
        packet = encoder.compress(kv, q, dict(input_ids=x, context_length=n))
        encoded = _clock()
        buf = io.BytesIO()
        torch.save(packet, buf)
        saved = _clock()
        assert 0 < buf.tell() <= 2 * raw and clean(model) == stamp
        cost[name] = dict(branch=_branch(name, packet), raw=raw, size=buf.tell(),
                          digest=hashlib.sha256(buf.getbuffer()).hexdigest(),
                          compress=encoded - start, dump=saved - encoded,
                          encode_peak=torch.cuda.max_memory_allocated())
        packets[name] = buf
        del packet
    runs = {BASE: _decode(model, tok, kv, x, first, limit)}
    del kv, q, logits
    for name, (_, decoder) in codecs.items():
        buf = packets.pop(name)
        buf.seek(0)
        torch.cuda.reset_peak_memory_stats()
        start = _clock()
        packet = torch.load(buf, map_location="cpu", weights_only=True)
        loaded = _clock()
        layers = decoder.decompress(packet)
        restored = _clock()
        cost[name].update(load=loaded - start, restore=restored - loaded,
                          restore_peak=torch.cuda.max_memory_allocated(),
                          visible=_verify(layers, n))
        runs[name] = _decode(model, tok, layers, x, first, limit)
        assert clean(model) == stamp
        del layers, packet, buf
    return dict(id=row["id"], kind=row.get("kind", row.get("task")), n=n,
                prompt_sha=row["sha"], original_limit=row["limit"], limit=limit,
                first=first, pre=pre, cost=cost, runs=runs)


def _match(actual, expected):
    # Missing tail tokens after an early EOS are disagreements, not padding.
    paired = [x == y for x, y in zip(actual, expected)]
    return dict(sequence=int(actual == expected), first=int(paired[0]),
                prefix=paired.index(False) if False in paired else len(paired),
                hits=sum(paired), slots=max(len(actual), len(expected)))


def _grade(tok, root, row, item):
    # Called only after the entire assigned shard has finished inference.
    path = root / (row["id"] + ".refs")
    assert sha(path) == row["refs"] and row["id"] == item["id"]
    refs = read(path)
    runs = item["runs"]
    for width in WINDOWS:
        for name, modes in runs.items():
            for mode, result in modes.items():
                tokens = result["tokens"][:width]
                text = tok.decode(tokens, skip_special_tokens=True)
                if "task" in row:
                    from lbmetrics import score
                    from reference import scores
                    metrics = scores(text, refs["answers"])
                    metrics["lb"] = float(score(row["task"], text, refs["answers"], refs["classes"]))
                else:
                    metrics = per_answer(text, refs)
                base = runs[BASE][mode]["tokens"][:width]
                replay = modes["replay"]["tokens"][:width]
                result[str(width)] = dict(
                    scores=metrics, vs_bf16=_match(tokens, base), vs_replay=_match(tokens, replay),
                    agreement=int(text == tok.decode(base, skip_special_tokens=True)),
                )


def _matches(items):
    n = len(items)
    slots = sum(x["slots"] for x in items)
    hits = sum(x["hits"] for x in items)
    first = sum(x["first"] for x in items)
    same = sum(x["sequence"] for x in items)
    return dict(same=same, sequence_rate=same / n, first_rate=first / n,
                hits=hits, slots=slots, token_rate=hits / slots,
                after_first_rate=(hits - first) / (slots - n) if slots > n else None,
                mean_prefix=sum(x["prefix"] for x in items) / n)


def _group(rows, name):
    out = dict(n=len(rows), ratio=sum(r["cost"][name]["raw"] for r in rows) /
               sum(r["cost"][name]["size"] for r in rows))
    for mode in MODES:
        out[mode] = {}
        for width in map(str, WINDOWS):
            bf = [r["runs"][BASE][mode][width] for r in rows]
            got = [r["runs"][name][mode][width] for r in rows]
            scores = {metric: metric_summary([a["scores"][metric] for a in bf],
                                             [a["scores"][metric] for a in got])
                      for metric in bf[0]["scores"]}
            out[mode][width] = dict(
                scores=scores, vs_bf16=_matches([a["vs_bf16"] for a in got]),
                vs_replay=_matches([a["vs_replay"] for a in got]),
                bf16_vs_replay=_matches([a["vs_replay"] for a in bf]),
                agreement=sum(a["agreement"] for a in got) / len(got),
                shorter_limit=sum(r["limit"] < int(width) for r in rows),
            )
    return out


def summarize(tag):
    folder = POOL / "results" / tag
    task = read(folder / "run.json")
    shards = [read(folder / f"{i}.json") for i in range(task["parts"])]
    meta = shards[0]["meta"]
    selected = meta["selection"]["selected"]
    by_id = {}
    for i, part in enumerate(shards):
        assert part["part"] == i and part["meta"] == meta
        assert [r["id"] for r in part["rows"]] == selected[i::len(shards)]
        by_id.update((r["id"], r) for r in part["rows"])
    assert len(by_id) == len(selected)
    rows = [by_id[key] for key in selected]
    summary = dict(meta=meta, n=len(rows), candidates={})
    for name in task["names"]:
        branches = sorted({r["cost"][name]["branch"] for r in rows})
        summary["candidates"][name] = dict(
            all=_group(rows, name),
            branches={b: _group([r for r in rows if r["cost"][name]["branch"] == b], name)
                      for b in branches},
            kinds={k: _group([r for r in rows if r["kind"] == k], name)
                   for k in sorted({r["kind"] for r in rows})},
        )
        print("alternate", tag, name, {b: summary["candidates"][name]["branches"][b]["n"]
                                       for b in branches})
    save(folder / "summary.json", summary)
    return summary


def run(task, model, tok):
    if task.get("source"):
        return summarize(task["source"])
    import torch
    from profile_kv import module
    root, rows, plan = selection(task)
    names = task["names"]
    assert names and BASE not in names and len(names) == len(set(names))
    files = locked(names)
    if "locks" in task:
        assert files == task["locks"]
    helpers = {p: sha(BENCH / p) for p in (
        "common.py", "distill/continuation.py", "astra/upstream.py", "astra/profile_kv.py",
        "astra/teacher.py", "v13/lbmetrics.py", "v13/reference.py", "oj_proxy/metrics.py"
    )}
    meta = dict(tag=task["tag"], selection=plan, files=files, source=sha(HERE),
                helpers=helpers, modes=MODES, windows=WINDOWS,
                diagnostic="Same process, distinct decoder, CPU torch.save/load round trip.",
                units="Token and sequence rates are fractions. Performance and retention are percentages.")
    stamp = clean(model)
    codecs = {}
    items = []
    if rows:
        for name in names:
            cls = module(name).KVCompressor
            assert cls.query_window == 32 and not hasattr(cls, "observe_prefill")
            codecs[name] = cls(model, tok), cls(None, tok)
        assert clean(model) == stamp
        with torch.inference_mode():
            for i, row in enumerate(rows):
                item = _one(model, tok, codecs, root, row, stamp)
                items.append(item)
                print("alternate", task["tag"], i + 1, len(rows), item["kind"],
                      {k: v["branch"] for k, v in item["cost"].items()})
    del codecs
    assert clean(model) == stamp and files == locked(names)
    for row, item in zip(rows, items, strict=True):
        _grade(tok, root, row, item)
    folder = POOL / "results" / task["tag"]
    save(folder / f"{task['part']}.json",
         dict(part=task["part"], job=os.environ["SLURM_JOB_ID"], host=os.uname().nodename,
              meta=meta, rows=items))
    if all((folder / f"{i}.json").exists() for i in range(task["parts"])):
        try:
            (folder / "summarizing").mkdir()
        except FileExistsError:
            return
        summarize(task["tag"])
