"""Free decoding on an isolated, frozen set of public training texts. Grading runs after all workers exit."""

import json
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from continuation import complete_batched
from fusion import replays
from narrative import DIGEST, FILE, HERE, bucket, examples, f, read, sha
from shared185 import OLD

PLANSHA = "c5dcceb37a3e16b472657fdd0c406c5d868ca3114ae1f351ba9f365b1db25c96"
TRIALS = ("spectrum", "consistent", "fold", "offset", "scope")


def answer(model, tok, layers, n, s):
    ids = torch.nn.functional.pad(torch.tensor([s], device="cuda"), (n, 0))
    value = complete_batched(model, tok, layers, ids, n, 8).strip().casefold()
    return "abcd".index(value) if value in ("a", "b", "c", "d") else -1


def dest(job, shard):
    return bucket(job) / f"choice{shard}.json"


@torch.inference_mode()
def test():
    assert sha((HERE / "training.json").read_bytes()) == PLANSHA
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = f.codec(OLD.parent / "refine198/compress.py", 1, model, tok)
    out = []
    for h, p, suffixes in examples(tok):
        torch.cuda.reset_peak_memory_stats()
        t = f.seconds()
        ids = torch.tensor([p], device="cuda")
        n = len(p)
        _, kv, q = f.prefill(model, ids, 32)
        record = {
            "doc": h,
            "n": n,
            "index": [i for i, style, s in suffixes],
            "arms": {},
        }
        record["arms"]["bf16"] = [
            n * 147456,
            [answer(model, tok, kv, n, s) for i, style, s in suffixes],
        ]
        for name, layers, cost in replays(obj, kv, q, ids, TRIALS):
            assert cost * 1851 <= 1474560 * n
            values = [answer(model, tok, layers, n, s) for i, style, s in suffixes]
            record["arms"][name] = [cost, values]
            del layers
        assert set(record["arms"]) == {"bf16", *TRIALS} and not f.hooks(model)
        record["peak"] = torch.cuda.max_memory_allocated() / 2**30
        out.append(record)
        print(
            len(out), n, round(f.seconds() - t, 2), round(record["peak"], 3), flush=True
        )
        del kv, q
    dest(f.job, f.shard).write_text(json.dumps(out))


def report(job):
    rows = [r for sh in range(16) for r in read(dest(job, sh))]
    assert sha((HERE / "training.json").read_bytes()) == PLANSHA
    panel = read(HERE / "training.json")
    mapping = {r["body"]: r for r in panel["rows"]}
    assert len(rows) == len(mapping) == len({r["doc"] for r in rows})
    assert sha(FILE.read_bytes()) == DIGEST
    # Reference labels are accessible only to the grader after free generation.
    gold = pq.read_table(FILE, columns=["gold_label"])["gold_label"]
    target = []
    for r in rows:
        meta = mapping[r["doc"]]
        assert r["n"] == meta["n"] and r["index"] == [x[0] for x in meta["queries"]]
        target.append(
            [
                order.index(int(gold[i].as_py()) - 1)
                for i, order, style, n in meta["queries"]
            ]
        )
    y = np.array(target)
    assert y.size == panel["summary"]["questions"] and y.shape == (112, 10)
    pred = {k: np.array([r["arms"][k][1] for r in rows]) for k in rows[0]["arms"]}
    report = {
        "job": job,
        "prefixes": len(rows),
        "n": y.size,
        "peak": max(r["peak"] for r in rows),
        "arms": {},
    }
    idx = np.random.default_rng(772631).integers(0, len(rows), size=(10000, len(rows)))
    bf = pred["bf16"] == y
    base = bf.sum(1)[idx].sum(1)
    for name, values in pred.items():
        correct = values == y
        raw = sum(r["n"] * 147456 for r in rows)
        record = {
            "correct": int(correct.sum()),
            "styles": [int(correct[:, i::2].sum()) for i in (0, 1)],
            "performance": 100 * float(correct.sum() / bf.sum()),
            "invalid": int((values < 0).sum()),
            "match": int(((values == pred["bf16"]) & (values >= 0)).sum()),
            "ratio": raw / sum(r["arms"][name][0] for r in rows),
        }
        for ref in ("spectrum", "consistent"):
            b = pred[ref] == y
            d = correct.astype(int) - b
            record[ref] = {
                "gained": int((d > 0).sum()),
                "lost": int((d < 0).sum()),
                "paired95": np.quantile(
                    100 * d.sum(1)[idx].sum(1) / base, [0.025, 0.975]
                ).tolist(),
            }
        report["arms"][name] = record
        print(name, record)
    (HERE / "results/reading.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[2])
