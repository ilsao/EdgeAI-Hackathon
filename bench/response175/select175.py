"""Choose fixed calibration coefficients using only the two development panels."""

import json
import sys
from pathlib import Path

import splits
import torch
from affine import calibrate, stats
from checkdev import check
from dev import evaluate, f
from dev import metrics as drift
from mc import DATA, metrics, panel

HERE = Path(__file__).resolve().parent


def choices():
    initial = torch.load(DATA / "1021656/coef.pt", weights_only=True)
    hidden = torch.load(DATA / "1021766/coef.pt", weights_only=True)

    def scaled(w, k, v):
        return w * torch.tensor([k, v]).view(1, 2, 1, 1, 1)

    reference = scaled((initial[0] + initial[-1]) * 0.5, 0.6, 1.8)
    late = hidden[-1]
    mix = (late + hidden[0]) * 0.5
    common = (mix + initial[-1]) * 0.5
    return {
        "response175": reference,
        "hidden": scaled(mix, 0.6, 1.8),
        "deep": scaled(late, 1.0, 1.0),
        "together": scaled(common, 1.0, 1.9),
        "value": scaled(common, 0.0, 2.5),
        "context": scaled(late, 1.8, 2.4),
    }


def compare(model, tok, obj, weights, ids):
    _, kv, q = f.prefill(model, ids, 32)
    packet = obj.compress(kv, q, {"input_ids": ids, "context_length": ids.numel()})
    core, (shift, scale) = packet
    layers = obj.unpack(core)
    delta = shift.cuda().float() * scale.cuda()
    for i, (_, v, _) in enumerate(layers):
        v[0, :, 4:-4] = (v[0, :, 4:-4].float() + delta[i, :, None]).bfloat16()
    sig = stats(layers)
    for name, w in weights.items():
        yield name, kv, calibrate(layers, sig, w)


@torch.inference_mode()
def run():
    splits.configure("dev")
    splits.prepare("dev")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    base, _ = check("response175")
    obj = f.codec(base / "compress.py", 1, model, tok)
    weights = {k: v.cuda() for k, v in choices().items()}
    assert torch.equal(weights["response175"], obj.params["affine"])
    rows = []
    for ix in range(f.shard, 240, 16):
        ids = torch.load(DATA / f"prefix{ix}.pt", weights_only=True)[None].cuda()
        targets = None
        record = {}
        for name, kv, layers in compare(model, tok, obj, weights, ids):
            if targets is None:
                targets = panel(
                    model, tok, kv, torch.load(DATA / f"dev{ix}.pt", weights_only=True)
                )
                record["teacher"] = metrics(model, tok, kv, targets)
            record[name] = metrics(model, tok, layers, targets)
            del layers, kv
        rows.append(record)
        print("choices", ix, ids.numel())
    comparisons = []
    for i, p in enumerate(torch.load(f.tmp / "prefixes", weights_only=True)):
        ids = p[None].cuda()
        targets = None
        record = {}
        for name, kv, layers in compare(model, tok, obj, weights, ids):
            if targets is None:
                s, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
                targets = evaluate(model, kv, [(s.tolist(), min(20, limit))])
            record[name] = drift(model, layers, targets)[0]
            del layers, kv
        comparisons.append(record)
        print("long", i, ids.numel())
    out = DATA / f.job
    out.mkdir(exist_ok=True)
    (out / f"{f.shard}.json").write_text(json.dumps([rows, comparisons]))


def report(job):
    values = [json.loads((DATA / job / f"{i}.json").read_bytes()) for i in range(16)]
    race = [r for a, b in values for r in a]
    lb = [r for a, b in values for r in b]
    assert len(lb) == len(race) == 240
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
        print(
            k,
            row["right"],
            row["invalid"],
            *[round(v, 5) for v in row["race"][:2] + row["longbench"]],
        )
    ref = rows["response175"]
    for row in rows.values():
        r = row["race"]
        b = row["longbench"]
        row["loss"] = (
            0.25 * b[0] / ref["longbench"][0]
            + 0.15 * (1 - b[2]) / (1 - ref["longbench"][2])
            + 0.15 * r[0] / ref["race"][0]
            + 0.15 * (1 - r[1]) / (1 - ref["race"][1])
            + 0.30 * (1 - r[2]) / (1 - ref["race"][2])
        )
    valid = [
        k
        for k, y in rows.items()
        if y["right"] >= min(0.95 * den, ref["right"])
        and y["longbench"][0] <= 1.03 * ref["longbench"][0]
    ]
    best = min(valid, key=lambda k: rows[k]["loss"])
    if rows[best]["loss"] > 0.98:
        best = "response175"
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
    if sys.argv[1:2] == ["report"]:
        report(sys.argv[2])
    else:
        run()
