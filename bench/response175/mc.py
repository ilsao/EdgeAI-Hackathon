"""RACE train development: causal teacher scoring and free-running choice accuracy."""

import json
import sys
from pathlib import Path

import probes
import torch
from dev import baseline, f, logits, trajectory
from response import adjust, match

HERE = Path(__file__).resolve().parent
DATA = f.WORK / "response175"


def metrics(model, tok, layers, targets):
    result = []
    for s, gold, goal in targets:
        out = trajectory(model, layers, s, 4)
        lp = logits(model, layers, s, [0])[0]
        kl = (goal.exp() * (goal - lp)).sum()
        v = tok.decode(out, skip_special_tokens=True).strip().upper()
        result.append(
            [
                kl.item(),
                float(goal.argmax() == lp.argmax()),
                float(v == gold),
                float(v not in {"A", "B", "C", "D"}),
            ]
        )
    return result


def panel(model, tok, kv, questions):
    return [(s, gold, logits(model, kv, s, [0])[0]) for s, gold in questions]


def test(obj, kv, q, ids):
    base = obj.probe(kv, ids)
    obs = probes.teacher(kv, probes.queries(obj, kv, ids))
    peak = torch.stack([x[-1] for x in obs])
    rms = torch.stack([x[-2] for x in obs])
    rms = rms / rms.mean((1, 2), True).clamp_min(1e-9)
    scores, side, res = obj.prepare(kv, q, {"input_ids": ids})
    cases = {
        "control": (base, scores),
        "light": (peak * 0.07, scores),
        "rms": (peak, scores * rms.clamp(0.1, 10).pow(0.3)),
        "std": (peak * 0.25, scores * rms.clamp(0.1, 10).pow(0.15)),
    }
    packets = {k: obj.allocate(kv, s, side, res, p) for k, (p, s) in cases.items()}
    del res
    for name, core in packets.items():
        layers = obj.decompress(obj.finalize(kv, core))
        yield name, layers
        delta = match(layers, obs)
        yield name + "K", adjust(layers, delta, 1, 0)
        yield name + "KV", adjust(layers, delta, 1, 0.7)
        if name == "control":
            vals = probes.fit(layers, obs)
            probes.apply(layers, vals, 0.7)
            yield name + "V", layers
        del layers


@torch.inference_mode()
def go(start, count, version):
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = baseline(model, tok)
    results = []
    for ix in range(16 * start + f.shard, 16 * (start + count), 16):
        torch.cuda.reset_peak_memory_stats()
        ids = torch.load(DATA / f"prefix{ix}.pt", weights_only=True)[None].cuda()
        _, kv, q = f.prefill(model, ids, 32)
        t = f.seconds()
        if version == "head":
            it = test(obj, kv, q, ids)
        else:
            import dev_variants175

            it = dev_variants175.run(obj, kv, q, ids, version)
        targets = None
        record = {}
        for name, layers in it:
            if targets is None:
                targets = panel(
                    model, tok, kv, torch.load(DATA / f"dev{ix}.pt", weights_only=True)
                )
                record["teacher"] = metrics(model, tok, kv, targets)
            record[name] = metrics(model, tok, layers, targets)
            del layers
        print(
            "dev",
            ix,
            ids.numel(),
            round(f.seconds() - t, 3),
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )
        results.append(record)
        del kv, q
    folder = DATA / f.job
    folder.mkdir(exist_ok=True)
    (folder / f"{f.shard}.json").write_text(json.dumps(results))


def report(job):
    records = [
        r
        for i in range(16)
        for r in json.loads((DATA / job / f"{i}.json").read_bytes())
    ]
    result = {}
    for k in records[0]:
        a = torch.tensor([r[k] for r in records], dtype=torch.float64)
        mean = a.mean((0, 1)).tolist()
        sums = a.sum((0, 1)).tolist()
        result[k] = {
            "first_kl": mean[0],
            "agree": mean[1],
            "correct": sums[2],
            "invalid": sums[3],
            "performance": 100 * sums[2] / result["teacher"]["correct"]
            if k != "teacher"
            else 100.0,
        }
        print(k, *[round(v, 4) for v in result[k].values()])
    (HERE / "results" / f"{job}.json").write_text(
        json.dumps({"job": job, "n": 5 * len(records), "race": result}, indent=2) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        go(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
