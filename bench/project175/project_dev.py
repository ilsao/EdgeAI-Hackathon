"""Shared development helpers. Public training and LongBench dev data only."""

import json
import sys
from pathlib import Path

import splits
import torch
from checkdev import check
from dev import evaluate, f
from dev import metrics as drift
from mc import DATA, metrics, panel
from probes import queries
from shared_update import (
    attention_deltas,
    directions,
    exact,
    lloyd,
    normalized,
    replace,
)

HERE = Path(__file__).resolve().parent
OUT = f.WORK / "project175"


def variants(obj, kv, q, ids, mode):
    packet = obj.compress(kv, q, {"input_ids": ids, "context_length": ids.numel()})
    layers = obj.decompress(packet)
    yield "route175", layers
    codes = normalized(obj, packet[0][0][1])
    scores = obj.record[0]
    peaks = obj.record[1]
    if mode == "start":
        configs = [(0.0, 0.0, 1.0), (0.5, 0.0, 1.0), (0.0, 0.5, 1.0), (0.25, 0.25, 2.0)]
        options = [
            ("uniform", 0, 0.6),
            ("replay", 1, 0.6),
            ("proxy", 2, 0.6),
            ("mix", 3, 0.65),
            ("light", 3, 0.25),
            ("boost", 3, 1.1),
        ]
    elif mode == "attention":
        deltas = attention_deltas(obj, kv, layers, queries(obj, kv, ids))
        del layers
        for label, idx, rate in [
            ("moment", 0, 0.35),
            ("moment2", 0, 0.85),
            ("v1", 1, 0.5),
            ("v2", 1, 2.0),
            ("v3", 1, 5.0),
            ("head1", 2, 0.6),
            ("head2", 2, 2.4),
        ]:
            side = lloyd(codes + rate * deltas[idx])
            yield label, obj.decompress(replace(packet, side))
        return
    elif mode == "scale":
        configs = [
            (0.0, 0.0, 1.0),
            (0.25, 0.25, 2.0),
            (0.10, 0.10, 1.5),
            (0.0, 0.0, 3.0),
        ]
        options = [
            ("light", 1, 0.25, 0),
            ("weak", 1, 0.15, 0),
            ("mild", 2, 0.35, 0),
            ("uniform2", 0, 0.35, 0),
            ("val", 3, 0.35, 0),
            ("exact", 0, 0, 1),
            ("direct", 1, 0.20, 0.7),
            ("combine", 2, 0.25, 0.6),
            ("blend", 0, 0.4, 0.5),
        ]
        dz = directions(obj, kv, layers, scores, peaks, configs)
        del layers
        quant = exact(obj, kv) - codes
        for label, idx, rate, mix in options:
            if obj.record[2] >= 0.5:
                yield label, obj.decompress(packet)
                continue
            side = lloyd(codes + rate * dz[idx] + mix * quant)
            yield label, obj.decompress(replace(packet, side))
        return
    elif mode == "full":
        configs = [
            (0.0, 0.0, 1.0),
            (0.25, 0.25, 2.0),
            (0.10, 0.10, 1.5),
            (0.0, 0.0, 3.0),
        ]
        options = [
            ("light", 1, 0.25, 0),
            ("weak", 1, 0.15, 0),
            ("mild", 2, 0.35, 0),
            ("uniform2", 0, 0.35, 0),
            ("val", 3, 0.35, 0),
            ("combine", 2, 0.25, 0.6),
        ]
        dz = directions(obj, kv, layers, scores, peaks, configs)
        moment = attention_deltas(obj, kv, layers, queries(obj, kv, ids))[0]
        del layers
        yield "moment", obj.decompress(replace(packet, lloyd(codes + 0.35 * moment)))
        quant = exact(obj, kv) - codes
        for label, idx, rate, mix in options:
            if obj.record[2] >= 0.5:
                yield label, obj.decompress(packet)
                continue
            side = lloyd(codes + rate * dz[idx] + mix * quant)
            yield label, obj.decompress(replace(packet, side))
        return
    else:
        raise ValueError(mode)
    deltas = directions(obj, kv, layers, scores, peaks, configs)
    del layers
    yield "lloyd", obj.decompress(replace(packet, lloyd(codes)))
    for label, idx, rate in options:
        side = lloyd(codes + rate * deltas[idx])
        yield label, obj.decompress(replace(packet, side))


def observe(obj):
    alloc = obj.allocate

    def wrap(kv, scores, side, residual, stats, budget, weight):
        obj.record = (scores, stats, weight)
        return alloc(kv, scores, side, residual, stats, budget, weight)

    obj.allocate = wrap


@torch.inference_mode()
def run(mode, count):
    splits.configure("dev")
    splits.prepare("dev")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 38 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    folder, _ = check("route175")
    obj = f.codec(folder / "compress.py", 1, model, tok)
    observe(obj)
    rows = []
    for ix in range(f.shard, 16 * count, 16):
        ids = torch.load(DATA / f"prefix{ix}.pt", weights_only=True)[None].cuda()
        _, kv, q = f.prefill(model, ids, 32)
        targets = None
        record = {}
        for key, layers in variants(obj, kv, q, ids, mode):
            if targets is None:
                targets = panel(
                    model, tok, kv, torch.load(DATA / f"dev{ix}.pt", weights_only=True)
                )
                record["teacher"] = metrics(model, tok, kv, targets)
            record[key] = metrics(model, tok, layers, targets)
            del layers
        del kv, q
        rows.append(record)
        print("choices", ix, ids.numel())
    comparisons = []
    for i, p in enumerate(
        torch.load(f.tmp / "prefixes", weights_only=True)[
            : None if count == 15 else count
        ]
    ):
        ids = p[None].cuda()
        _, kv, q = f.prefill(model, ids, 32)
        targets = None
        record = {}
        for key, layers in variants(obj, kv, q, ids, mode):
            if targets is None:
                s, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
                targets = evaluate(model, kv, [(s.tolist(), min(20, limit))])
            record[key] = drift(model, layers, targets)[0]
            del layers
        del kv, q
        comparisons.append(record)
        print("long", i, ids.numel())
    out = OUT / f.job
    out.mkdir(exist_ok=True, parents=True)
    (out / f"{f.shard}.json").write_text(json.dumps([rows, comparisons]))


def report(job):
    values = [json.loads((OUT / job / f"{i}.json").read_bytes()) for i in range(16)]
    race = [r for a, b in values for r in a]
    lb = [r for a, b in values for r in b]
    if len(race) == 240:
        assert len(lb) == 240
    rows = {}
    den = sum(y[2] for r in race for y in r["teacher"])
    for k in lb[0]:
        a = torch.tensor([r[k] for r in race], dtype=torch.float64).flatten(0, 1)
        b = torch.tensor([r[k] for r in lb], dtype=torch.float64)
        row = {
            "race": a.mean(0).tolist(),
            "right": int(a[:, 2].sum()),
            "invalid": int(a[:, 3].sum()),
            "longbench": b.mean(0).tolist(),
        }
        rows[k] = row
    ref = rows["route175"]
    for k, row in rows.items():
        r = row["race"]
        b = row["longbench"]
        row["loss"] = (
            0.25 * b[0] / ref["longbench"][0]
            + 0.15 * (1 - b[2]) / (1 - ref["longbench"][2])
            + 0.15 * r[0] / ref["race"][0]
            + 0.15 * (1 - r[1]) / (1 - ref["race"][1])
            + 0.30 * (1 - r[2]) / (1 - ref["race"][2])
        )
        print(
            k,
            row["right"],
            row["invalid"],
            *[round(v, 5) for v in row["race"][:2] + row["longbench"] + [row["loss"]]],
        )
    valid = [
        k
        for k, y in rows.items()
        if y["right"] >= ref["right"]
        and y["longbench"][0] <= 1.03 * ref["longbench"][0]
    ]
    best = min(valid, key=lambda k: rows[k]["loss"])
    print("chosen", best, den)
    (HERE / "results" / f"{job}.json").write_text(
        json.dumps(
            {
                "dev": len(lb),
                "race": len(race) * 5,
                "bf16": den,
                "values": rows,
                "best": best,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        run(sys.argv[1], int(sys.argv[2]))
