"""Estimate transfer of offline calibration on two development panels."""

import json
import sys
from pathlib import Path

import splits
import torch
from affine import calibrate, stats
from dev import baseline, evaluate, f
from dev import metrics as drift
from dev_variants175 import configure
from mc import DATA, metrics, panel
from probes import queries, teacher

HERE = Path(__file__).resolve().parent


def tests(obj, kv, q, ids, w):
    obs = teacher(kv, queries(obj, kv, ids))
    peak = torch.stack([r[-1] for r in obs])
    state = obj.prepare(kv, q, {"input_ids": ids})
    core = obj.allocate(kv, *state, peak)
    del state
    layers = obj.decompress(obj.finalize(kv, core))
    rms = stats(layers)
    yield "raw", layers
    for name, coef in [
        ("early", w[0]),
        ("middle", w[1]),
        ("late", w[3]),
        ("strong", w[3] * 2),
        ("boost", w[3] * 3.5),
        ("keys", w[3] * w.new_tensor([2, 0]).view(1, 2, 1, 1, 1)),
        ("values", w[3] * w.new_tensor([0, 2]).view(1, 2, 1, 1, 1)),
    ]:
        yield name, calibrate(layers, rms, coef)


@torch.inference_mode()
def run(job, count, lcount):
    splits.configure("dev")
    splits.prepare("dev")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = baseline(model, tok)
    configure(obj)
    obj.priority, obj.error, obj.budget = 0.5, 0.35, 16
    w = torch.load(DATA / job / "coef.pt", weights_only=True).cuda()
    rows = []
    for ix in range(f.shard, 16 * count, 16):
        ids = torch.load(DATA / f"prefix{ix}.pt", weights_only=True)[None].cuda()
        _, kv, q = f.prefill(model, ids, 32)
        targets = None
        record = {}
        for name, layers in tests(obj, kv, q, ids, w):
            if targets is None:
                targets = panel(
                    model, tok, kv, torch.load(DATA / f"dev{ix}.pt", weights_only=True)
                )
                record["teacher"] = metrics(model, tok, kv, targets)
            record[name] = metrics(model, tok, layers, targets)
            del layers
        rows.append(record)
        print("choices", ix, ids.numel())
        del kv, q
    comparisons = []
    for i, p in enumerate(torch.load(f.tmp / "prefixes", weights_only=True)[:lcount]):
        ids = p[None].cuda()
        _, kv, q = f.prefill(model, ids, 32)
        targets = None
        record = {}
        for name, layers in tests(obj, kv, q, ids, w):
            if targets is None:
                s, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
                targets = evaluate(model, kv, [(s.tolist(), min(16, limit))])
            record[name] = drift(model, layers, targets)[0]
            del layers
        comparisons.append(record)
        print("long", i, ids.numel())
        del kv, q
    out = DATA / f.job
    out.mkdir(exist_ok=True)
    (out / f"{f.shard}.json").write_text(json.dumps([rows, comparisons]))


def report(job):
    values = [json.loads((DATA / job / f"{i}.json").read_bytes()) for i in range(16)]
    race = [r for a, b in values for r in a]
    lb = [r for a, b in values for r in b]
    rows = {}
    for k in race[0]:
        a = torch.tensor([r[k] for r in race], dtype=torch.float64).flatten(0, 1)
        b = (
            torch.tensor([r[k] for r in lb], dtype=torch.float64)
            if k in lb[0]
            else None
        )
        row = {
            "race": a.mean(0).tolist(),
            "right": int(a[:, 2].sum()),
            "invalid": int(a[:, 3].sum()),
            "longbench": b.mean(0).tolist() if b is not None else [],
        }
        rows[k] = row
        print(
            k,
            row["right"],
            row["invalid"],
            *[round(v, 5) for v in row["race"][:2] + row["longbench"]],
        )
    (HERE / "results" / f"{job}.json").write_text(
        json.dumps({"dev": len(lb), "race": len(race) * 5, "values": rows}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
