"""Fixed development task scores and paired stability against BF16."""

import json
import sys

import splits
import torch
from correct import variants
from panel176 import items, load
from pooldev import HERE, read, result
from real185 import score_group
from score import ready
from shared185 import f, folder, predecessor
from trade185 import codec, scores_row


def candidates():
    table = json.loads((HERE / "results/split.json").read_bytes())
    names = [k for k in table["loss"] if k not in ("fit176", "lift185")]
    best = sorted(names, key=lambda k: (-table["race"][k]["correct"], table["loss"][k]))
    selected = best[:2]
    for k in sorted(names, key=table["loss"].get):
        if k not in selected:
            selected.append(k)
            break
    return selected


@torch.inference_mode()
def run(stage):
    picked = candidates()
    print("Starting", picked)
    model, tok = load()
    obj = codec(model, tok)
    old = predecessor(model, tok)
    rows = splits.fixed_batch("dev")
    output = []
    for tag, ix, ids in items("delay", 15):
        if tag == "race":
            continue
        sample = rows[ix]
        n = ids.numel()
        row = scores_row(tag, ix, ids)
        assert n == sample["cut"] and row["weight"] < 0.5
        _, kv, q = f.prefill(model, ids, 32)
        s, limit = torch.load(f.tmp / f"suffix{ix}", weights_only=True)
        t = f.seconds()
        texts = {}
        for name, layers, b, _ in variants(old, obj, kv, q, ids, row):
            if name in picked:
                assert b * 1851 <= n * 1474560
                texts[name] = score_group(model, tok, tag, ids, s, limit, layers)
            del layers
        assert set(texts) == set(picked)
        print(stage, ix, n, round(f.seconds() - t, 2), flush=True)
        output.append({"id": sample["id"], "mode": tag, "n": n, "texts": texts})
        del kv, q, row
    del obj, old, model, tok
    answer = f.source(rows, ("answers", "all_classes"))
    earlier = {
        (x["id"], x["mode"]): x
        for x in json.loads(
            (
                folder("1024984" if f.shard < 8 else "1024985") / f"real-{f.shard}.json"
            ).read_bytes()
        )
    }
    for sample, item in zip(rows, output, strict=True):
        key = item["id"]
        assert sample["id"] == key
        source = answer[key]
        spec = {
            **sample,
            "answers": source["answers"],
            "classes": source["all_classes"],
        }
        ref = earlier[key, item["mode"]]
        assert ref["n"] == item["n"]
        item.update(
            base=ref["base"],
            score={
                **ref["score"],
                **{k: float(f.score(spec, s)) for k, s in item.pop("texts").items()},
            },
        )
    result(stage).write_text(json.dumps(output, allow_nan=False))


def report(stage, jobs):
    import numpy as np

    ready(stage, jobs)
    rows = read(stage, jobs)
    assert len({x["id"] for x in rows}) == len(rows) == 240
    b = np.array([r["base"] for r in rows])
    rng = np.random.default_rng(176604)
    sub = rng.random((20000, len(rows)), dtype=np.float32).argpartition(29, axis=1)[
        :, :30
    ]
    base = b[sub].sum(1)
    table = {"jobs": jobs, "n": len(rows), "base": float(b.sum()), "data": {}}
    for k in rows[0]["score"]:
        s = np.array([r["score"][k] for r in rows])
        perf = 100 * s[sub].sum(1) / base
        table["data"][k] = {
            "performance": float(100 * s.sum() / b.sum()),
            "rms": float(np.mean((s - b) ** 2) ** 0.5),
            "below95": float(np.mean(perf < 95)),
            "p10": float(np.quantile(perf, 0.1)),
        }
    print(table)
    (HERE / "results" / (stage + "-risk.json")).write_text(
        json.dumps(table, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        run(sys.argv[1])
    elif not f.shard:
        for stage in sys.argv[2:]:
            report(stage, sys.argv[1])
            if stage == "short":
                from output import summarize

                summarize(stage, sys.argv[1])
