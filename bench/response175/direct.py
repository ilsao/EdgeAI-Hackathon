"""Isolate continuation fit on LongBench development inputs. No validation IO."""

import json
import sys

import splits
import torch
from affinity import demand
from causal import fit, measure, modify, solve
from checkdev import check
from dev import evaluate, f, metrics
from mc import DATA, HERE
from probes import queries, teacher
from select175 import choices


def truncate(cache):
    return [(t[0][:, :, :-1], t[1][:, :, :-1]) for t in cache]


@torch.inference_mode()
def run():
    cached = DATA / "1021881" / f"{f.shard}.json"
    if cached.exists():
        assert len(json.loads(cached.read_bytes())) == len(splits.fixed_batch("dev"))
        dest = DATA / f.job
        dest.mkdir(exist_ok=True)
        (dest / cached.name).write_bytes(cached.read_bytes())
        print("reuse completed shard", f.shard)
        return
    splits.configure("dev")
    splits.prepare("dev")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 40 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    folder, _lock = check("response175")
    obj = f.codec(folder / "compress.py", 1, model, tok)
    best = json.loads((HERE / "results/1021817.json").read_bytes())["best"]
    obj.params["affine"] = choices()[best].cuda()
    params = torch.load(DATA / "1021864/demand.pt", weights_only=True).cuda()
    out = []
    for i, p in enumerate(torch.load(f.tmp / "prefixes", weights_only=True)):
        s, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
        _, kv, q = f.prefill(model, p[None].cuda(), 32)
        delayed = demand(kv, q, params)
        del kv, q
        ids = torch.cat([p, s])[None].cuda()
        _, kv, q = f.prefill(model, ids, 32)
        direct = demand(kv, q, params)
        peak, obs, confidence = measure(obj, kv, ids)
        width = len(confidence)
        body = peak[:, :, 4:-4]
        fraction = float(body[:, :, -64:].sum() / body.sum().clamp_min(1e-8))
        w = min(1.0, max(0.0, (max(fraction, 1 - width / 16) - 0.35) * 4))
        detail = min(96, max(32, (body > 0.035).sum().item() * 148 / ids.numel()))
        state = obj.prepare(kv, q, {"input_ids": ids})
        targets = evaluate(
            model, truncate(kv), [(ids[0, -1:].tolist(), min(28, limit))]
        )
        observations = {}
        if w < 1:
            broad = torch.stack([r[-1] for r in teacher(kv, queries(obj, kv, ids))])
            mix = w * peak + (1 - w) * broad
            core = obj.allocate(kv, *state, mix, 16 + (detail - 16) * w)
            rec = obj.decompress(obj.finalize(kv, core, obs, w))
            observations["current"] = metrics(model, truncate(rec), targets)[0]
            del rec
        obj.priority = 0.6
        obj.error = 1.0
        oldweight = obj.params["affine"]
        for label, budget in [("focus", detail), ("strong", 96)]:
            core = obj.allocate(kv, *state, peak, budget)
            packet = obj.finalize(kv, core, obs, 0)
            layer = obj.decompress(packet)
            observations[label] = metrics(model, truncate(layer), targets)[0]
            reg = fit(layer, obs)
            for ridge in [0.001, 0.03]:
                candidate = modify(layer, solve(reg, ridge))
                observations[label + str(ridge)] = metrics(
                    model, truncate(candidate), targets
                )[0]
                del candidate
            del layer
            obj.params["affine"] = torch.zeros_like(oldweight)
            plain = obj.decompress(packet)
            observations[label + "plain"] = metrics(model, truncate(plain), targets)[0]
            reg = fit(plain, obs)
            candidate = modify(plain, solve(reg, 0.001))
            observations[label + "direct"] = metrics(
                model, truncate(candidate), targets
            )[0]
            obj.params["affine"] = oldweight
            del candidate, plain
        obj.priority = 0.5
        obj.error = 0.35
        if w == 1:
            core = obj.allocate(kv, *state, peak, detail)
            rec = obj.decompress(obj.finalize(kv, core, obs, w))
            observations["current"] = metrics(model, truncate(rec), targets)[0]
            del rec
        out.append(
            {
                "delayed": delayed,
                "direct": direct,
                "weight": w,
                "width": width,
                "values": observations,
            }
        )
        print("dev", i, ids.numel(), round(delayed, 3), round(direct, 3), round(w, 3))
        del kv, state, obs
    dest = DATA / f.job
    dest.mkdir(exist_ok=True)
    (dest / f"{f.shard}.json").write_text(json.dumps(out))


def report(job):
    data = [
        r
        for i in range(16)
        for r in json.loads((DATA / job / f"{i}.json").read_bytes())
    ]
    assert len(data) == 240
    scores = {}
    for key in ["delayed", "direct", "weight", "width"]:
        z = torch.tensor([r[key] for r in data]).float()
        scores[key] = torch.quantile(
            z, torch.tensor([0.0, 0.05, 0.1, 0.5, 0.9, 0.95, 1.0])
        ).tolist()
        print(key, scores[key], "above half", int((z > 0.5).sum()))
    for name, part in [
        ("all", data),
        ("open", [r for r in data if r["width"] == 16]),
        ("short", [r for r in data if r["width"] < 16]),
    ]:
        a = {}
        for k in data[0]["values"]:
            x = torch.tensor([r["values"][k] for r in part])
            a[k] = x.mean(0).tolist()
            print(name, k, len(part), *[round(v, 4) for v in a[k]])
        scores[name] = a
    (HERE / "results" / f"{job}.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        run()
