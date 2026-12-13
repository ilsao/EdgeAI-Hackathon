"""Free generation on the locked QuALITY *training* diagnostic, scored after inference."""

import json
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from formats import observe, score_path
from geometry import options
from narrative import DIGEST, FILE, HERE, examples, f, read, sha
from projection import HERE as OUT
from projection import KIND, loc
from reading import PLANSHA
from shared185 import OLD

TRIALS = KIND[1:]


@torch.inference_mode()
def run(refjob):
    assert sha((HERE / "training.json").read_bytes()) == PLANSHA
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = f.codec(OLD.parent / "refine198/compress.py", 1, model, tok)
    codes = [tok.encode(x, add_special_tokens=False) for x in "ABCD"]
    assert all(len(x) == 1 for x in codes)
    letters = torch.tensor(codes, device="cuda").flatten()
    records = []
    ref = read(score_path(refjob, f.shard))
    for ix, (h, p, suffixes) in enumerate(examples(tok)):
        begin = f.seconds()
        ids = torch.tensor([p], device="cuda")
        n = len(p)
        _, kv, q = f.prefill(model, ids, 32)
        rec = {"doc": h, "arms": {}}
        assert h == ref[ix]["doc"]

        def judge(name, layers, rec=rec, n=n, suffixes=suffixes, ix=ix):
            z = [
                observe(
                    model,
                    tok,
                    layers,
                    torch.nn.functional.pad(torch.tensor([s], device="cuda"), (n, 0)),
                    n,
                    8,
                    letters,
                )
                for _, _, s in suffixes
            ]
            if name == "consistent":
                assert z == ref[ix]["arms"][name]
            rec["arms"][name] = z

        rec["arms"].update(
            {k: ref[ix]["arms"][k] for k in ("bf16", "spectrum", "fold")}
        )
        rec.update(n=n, cost={}, stats={})
        for name, live, cost, info in options(obj, kv, q, ids, TRIALS):
            assert cost * 1851 <= n * 1474560
            rec["cost"][name] = cost
            rec["stats"][name] = info
            judge(name, live)
            del live
        records.append(rec)
        print(ix, round(f.seconds() - begin, 2))
        del kv, q
    loc(f.job, "novels", f.shard).write_text(json.dumps(records))


def report(job):
    assert (
        sha(FILE.read_bytes()) == DIGEST
        and sha((HERE / "training.json").read_bytes()) == PLANSHA
    )
    data = [r for sh in range(16) for r in read(loc(job, "novels", sh))]
    manifest = {r["body"]: r["queries"] for r in read(HERE / "training.json")["rows"]}
    assert len({r["doc"] for r in data}) == len(data) == len(manifest)
    gold = pq.read_table(FILE, columns=["gold_label"])["gold_label"]
    y = np.array(
        [
            [
                [order.index(int(gold[i].as_py()) - 1), style]
                for i, order, style, n in manifest[r["doc"]]
            ]
            for r in data
        ]
    )
    pred = {
        k: np.array([r["arms"][k] for r in data])
        for k in ("bf16", "spectrum", "fold", *TRIALS)
    }
    ref = read(HERE / "results/reading.json")
    result = {"job": job, "summary": {}}
    for k, z in pred.items():
        counts = {}
        for u, metric in enumerate(("strict", "restricted", "leading")):
            values = z[:, :, u]
            correct = values == y[:, :, 0]
            invalid = values < 0
            counts[metric] = {
                "correct": int(correct.sum()),
                "invalid": int(invalid.sum()),
                "by_style": [
                    {
                        "n": int((y[:, :, 1] == s).sum()),
                        "correct": int((correct & (y[:, :, 1] == s)).sum()),
                        "invalid": int((invalid & (y[:, :, 1] == s)).sum()),
                    }
                    for s in (0, 1)
                ],
                "agree": int(((values == pred["bf16"][:, :, u]) & ~invalid).sum()),
            }
        if k in ref["arms"]:
            assert counts["strict"]["correct"] == ref["arms"][k]["correct"]
        if k in TRIALS:
            counts["ratio"] = sum(r["n"] * 147456 for r in data) / sum(
                r["cost"][k] for r in data
            )
            counts["fitted"] = sum(r["stats"][k].get("fits", 0) for r in data)
        result["summary"][k] = counts
        print(k, counts)
    (OUT / "results/novels.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        run("1027504")
    else:
        report(sys.argv[2])
