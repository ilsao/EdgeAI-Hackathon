"""Dev-only rate tradeoffs for sparse residual correction on unseen questions."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from cache185 import key
from panel176 import grade, items, labels, load, size
from pilot185 import prepared
from shared185 import OLD, f, folder

HERE = Path(__file__).resolve().parent


def codec(model, tok):
    p = OLD.parent / "lift185"
    lock = json.loads((HERE.parent / "lift185/lift185.json").read_bytes())
    assert all(
        hashlib.sha256((p / k).read_bytes()).hexdigest() == v for k, v in lock.items()
    )
    return f.codec(p / "compress.py", 1, model, tok)


def scores_row(tag, ix, ids):
    source = "1024266" if (folder("1024266") / key(tag, ix)).exists() else "1024571"
    return prepared(source, tag, ix, ids)


def update(obj, kv, ids, q, row, plans):
    glob = obj.finalize.__globals__
    n = ids.numel()
    w = row["weight"]
    obj.importance = lambda *_: row["scores"].cuda()
    if w >= 0.5:
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
        for name, _, _ in plans:
            yield name, obj.decompress(packet), size(packet), 0
        return
    rec_probe = glob["future_queries"](obj, kv, ids)
    obs = glob["measure"](obj, kv, ids, False)[1] if w else None
    state = obj.prepare(kv, q, {"input_ids": ids})
    original = obj.reclaimed
    for name, credit, power in plans:
        obj.reclaimed = original - credit
        for tight in (0, 1, 2):
            core = obj.allocate(
                kv, *state, row["peaks"].cuda(), row["budget"], w, tight
            )
            data = obj.finalize(kv, core, obs, w)
            codes = glob["normalized"](obj, data[0][0][1])
            dz = glob["directions"](obj, kv, obj.recover(data), state[0])
            data = glob["replace"](data, glob["lloyd"](codes + 0.35 * dz))
            wire = glob["wire185"](obj, data)
            room = 1474560 * n // 1852 - size(wire) - 3072
            if room >= 0 and (tight or room >= 3 * 288 * 74):
                break
        rec = obj.recover(data)
        count = min(40 if not credit else 120, room // (288 * 74))
        assert count > 0
        err = glob["pair_scores"](rec, kv, rec_probe)[0]
        score = err / err.mean(-1, True).clamp_min(1e-8).pow(power)
        block = glob["compact_pair"](rec, kv, score, count)
        result = glob["compact_add"](rec, block)
        cost = size((wire, block, False))
        assert cost * 1851 <= n * 1474560
        yield name, result, cost, count
        del rec, result, core, data, wire, err, score, block
    obj.reclaimed = original


def plans(stage):
    if stage == "screen":
        return [
            ("lift185", 0, 0.5),
            ("c24", 24, 0.5),
            ("c60", 60, 0.5),
            ("c105", 105, 0.5),
            ("c165", 165, 0.5),
        ]
    if stage == "confirm":
        return [("lift185", 0, 0.5), *json.loads((HERE / "top.json").read_bytes())]
    raise ValueError(stage)


@torch.inference_mode()
def run(stage):
    model, tok = load()
    obj = codec(model, tok)
    rows = []
    nrows = 5 if stage == "screen" else 15
    for tag, ix, ids in items("delay", nrows):
        t = f.seconds()
        row = scores_row(tag, ix, ids)
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, 32)
        gold = labels(model, tok, tag, ix, kv, ids)
        result = {}
        for name, layers, cost, num in update(obj, kv, ids, q, row, plans(stage)):
            result[name] = {
                "metrics": grade(model, tok, tag, layers, gold),
                "size": cost,
                "rows": num,
            }
            del layers
        rows.append({"tag": tag, "ix": ix, "n": n, "data": result})
        print(tag, ix, n, round(f.seconds() - t, 2), flush=True)
        del row, kv, q, gold
    (folder() / f"{stage}-{f.shard}.json").write_text(json.dumps(rows, allow_nan=False))


def report(stage, job):
    rows = [
        r
        for i in range(16)
        for r in json.loads(
            (
                folder(job.split(",")[i // 8 if "," in job else 0])
                / f"{stage}-{i}.json"
            ).read_bytes()
        )
    ]
    summary = {}
    for tag in ("race", "delayed"):
        group = [r for r in rows if r["tag"] == tag]
        assert len(group) == (80 if stage == "screen" else 240)
        summary[tag] = {}
        for name, _, _ in plans(stage):
            totals = [r["data"][name] for r in group]
            metrics = torch.tensor(
                [r["metrics"] for r in totals], dtype=torch.float64
            ).reshape(-1, 4)
            summary[tag][name] = {
                "metrics": metrics.mean(0).tolist(),
                "n": len(metrics),
                "ratio": 147456
                * sum(r["n"] for r in group)
                / sum(x["size"] for x in totals),
            }
            if tag == "race":
                summary[tag][name].update(correct=int(metrics[:, 2].sum()))

    def error(k):
        r = summary["race"][k]["metrics"]
        d = summary["delayed"][k]["metrics"]
        return [r[0], 1 - r[1], 1 - r[2], d[0], 1 - d[2], 1 - d[3]]

    weights = [0.1, 0.1, 0.30, 0.20, 0.15, 0.15]
    loss = {
        k: sum(w * x / y for w, x, y in zip(weights, error(k), error("lift185")))
        for k in summary["delayed"]
    }
    print(summary, loss)
    report = {"job": job, "dev": summary, "loss": loss}
    (HERE / (stage + ".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if stage == "screen":
        best = sorted(plans(stage)[1:], key=lambda p: loss[p[0]])[:2]
        (HERE / "top.json").write_text(json.dumps(best, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        run(sys.argv[1])
    else:
        report(*sys.argv[1:3])
