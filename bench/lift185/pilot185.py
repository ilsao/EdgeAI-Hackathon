"""Paired development-only trials. A held-out prompt is accessed only during grading."""

import json
import sys

import torch
from cache185 import fingerprint, key
from panel176 import grade, items, labels, load, size
from shared185 import f, folder, predecessor, write


def prepared(source, tag, ix, ids):
    row = torch.load(
        folder(source) / key(tag, ix), weights_only=True, map_location="cpu"
    )
    assert row["tag"] == tag and row["hash"] == fingerprint(ids)
    return row


@torch.inference_mode()
def trial(source, name, count, mode, variants, construct=None):
    model, tok = load()
    obj = predecessor(model, tok)
    kit = construct(obj) if construct else None
    out = []
    dest = folder() / f"{name}-{f.shard}.json"
    for tag, ix, ids in items(mode, count):
        row = prepared(source, tag, ix, ids)
        n = ids.numel()
        torch.cuda.reset_peak_memory_stats()
        _, kv, queries = f.prefill(model, ids, 32)
        packet = row["packet"]
        rec = obj.decompress(packet)
        gold = labels(model, tok, tag, ix, kv, ids)
        values = {"fit176": row["fit176"]}
        costs = {"fit176": size(packet)}
        if tag == "race":
            values["bf16"] = row["bf16"]
        extras = {}
        t = f.seconds()
        for label, layers, cost, extra in variants(
            obj, kit, kv, queries, ids, rec, row
        ):
            values[label] = grade(model, tok, tag, layers, gold)
            costs[label] = cost
            extras[label] = extra
            del layers
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        print(tag, ix, n, name, round(f.seconds() - t, 2), peak, flush=True)
        assert not f.hooks(model)
        out.append(
            {
                "mode": tag,
                "ix": ix,
                "n": n,
                "scores": values,
                "size": costs,
                "extras": extras,
                "peak": peak,
            }
        )
        del row, kv, rec, packet, gold, queries
    dest.write_text(json.dumps(out, allow_nan=False))


def report(job, name, shards=16):
    indices = [j for j in range(shards) if (folder(job) / f"{name}-{j}.json").exists()]
    rows = [
        r
        for j in indices
        for r in json.loads((folder(job) / f"{name}-{j}.json").read_bytes())
    ]
    out = {"job": job, "stage": name, "peak_GiB": max(x["peak"] for x in rows)}
    for mode in ("race", "delayed", "prompt"):
        group = [r for r in rows if r["mode"] == mode]
        if not group:
            continue
        methods = {}
        for k in group[0]["scores"]:
            v = torch.tensor(
                [r["scores"][k] for r in group], dtype=torch.float64
            ).reshape(-1, 4)
            obs = {"n": len(v), "metrics": v.mean(0).tolist()}
            if mode == "race":
                obs.update(correct=int(v[:, 2].sum()), invalid=int(v[:, 3].sum()))
            if k != "bf16":
                b = sum(r["size"][k] for r in group)
                if b:
                    obs.update(
                        ratio=sum(147456 * r["n"] for r in group) / b,
                        lowest=min(147456 * r["n"] / r["size"][k] for r in group),
                    )
                if k != "fit176":
                    extra = group[0]["extras"][k]
                    obs.update(
                        {
                            key: sum(x["extras"][k][key] for x in group) / len(group)
                            for key in extra
                        }
                    )
            methods[k] = obs
        out[mode] = methods
    out["shards"] = indices
    suffix = "" if len(indices) == 16 else "-interim"
    write(f"{job}-{name}{suffix}", out)


if __name__ == "__main__":
    report(*sys.argv[1:3], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
