"""Fixed development task scores and paired stability against BF16."""

import json
import sys

import splits
import torch
from actual import report
from fd import HERE, codec, read, result, summarize
from full import variants
from make import SUB, digest
from panel176 import grade, items, labels, load, size
from real185 import score_group
from shared185 import f, folder, predecessor
from trade185 import scores_row


def candidates():
    return ["wide"]


@torch.inference_mode()
def run(stage):
    picked = candidates()
    print("Starting", picked)
    model, tok = load()
    obj = codec(model, tok)
    old = predecessor(model, tok)
    rows = splits.fixed_batch("dev")
    output = []
    summaries = []
    for tag, ix, ids in items("delay", 15):
        sample = rows[ix] if tag != "race" else None
        n = ids.numel()
        row = scores_row(tag, ix, ids)
        assert tag == "race" or (n == sample["cut"] and row["weight"] < 0.5)
        _, kv, q = f.prefill(model, ids, 32)
        gold = labels(model, tok, tag, ix, kv, ids)
        t = f.seconds()
        texts = {}
        for name, layers, b, _ in variants(old, obj, kv, q, ids, row):
            if name in picked:
                assert b * 1851 <= n * 1474560
                summaries.append(
                    {
                        "tag": tag,
                        "n": n,
                        "ix": ix,
                        "peak": torch.cuda.max_memory_allocated() / 2**30,
                        "debug": {},
                        "metrics": {
                            "fit176": row["fit176"],
                            name: grade(model, tok, tag, layers, gold),
                        },
                        "size": {"fit176": size(row["packet"]), name: b},
                    }
                )
                if tag != "race":
                    s, limit = torch.load(f.tmp / f"suffix{ix}", weights_only=True)
                    texts[name] = score_group(model, tok, tag, ids, s, limit, layers)
                break
        else:
            raise RuntimeError("no matching trial")
        del layers, gold
        if tag == "race":
            del kv, q, row
            continue
        assert set(texts) == set(picked)
        print(stage, ix, n, round(f.seconds() - t, 2), flush=True)
        output.append({"id": sample["id"], "mode": tag, "n": n, "texts": texts})
        del kv, q, row
    result("replay").write_text(json.dumps(summaries, allow_nan=False))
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


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run("stable")
    else:
        from fd import read

        summarize("replay", sys.argv[1])
        report("stable", sys.argv[1])
        orig = read("answers", "1025645")
        now = read("stable", sys.argv[1])
        assert [(x["id"], x["base"]) for x in orig] == [
            (x["id"], x["base"]) for x in now
        ]
        doc = {
            "changed": sum(
                a["score"]["wide"] != b["score"]["wide"]
                for a, b in zip(orig, now, strict=True)
            ),
            "n": len(now),
            "job": sys.argv[1],
            "source": digest(SUB / "focus188/compress.py"),
        }
        print(doc)
        (HERE / "results" / "changes.json").write_text(json.dumps(doc, indent=2) + "\n")
