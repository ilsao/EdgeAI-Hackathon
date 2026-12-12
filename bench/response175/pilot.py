"""Measure compressed continuation affinity and the head-wise ridge fit on fixed RACE dev."""

import json
import sys
from pathlib import Path

import causal
import torch
from mc import DATA, baseline, f, metrics, panel

HERE = Path(__file__).resolve().parent


@torch.inference_mode()
def run(count):
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = baseline(model, tok)
    rows = []
    for ix in range(f.shard, 16 * count, 16):
        p = torch.load(DATA / f"prefix{ix}.pt", weights_only=True)
        questions = torch.load(DATA / f"dev{ix}.pt", weights_only=True)
        for mode in ["delayed", "prompt"]:
            ids = (
                p
                if mode == "delayed"
                else torch.cat([p, torch.tensor(questions[0][0])])
            )
            ids = ids[None].cuda()
            _, kv, q = f.prefill(model, ids, 32)
            n = ids.numel()
            stats, obs, c = causal.measure(obj, kv, ids)
            state = obj.prepare(kv, q, {"input_ids": ids})
            core = obj.allocate(kv, *state, stats)
            del state
            layers = obj.decompress(obj.finalize(kv, core))
            reg = causal.fit(layers, obs)
            s = stats[:, :, 4:-4]
            info = [
                len(c),
                c[0],
                sum(c) / len(c),
                float((s > 0.035).sum()) / n,
                float(s[:, :, -64:].sum() / s.sum()),
                float(s[:, :, -12:].sum() / s.sum()),
                float(s.max(-1).values.mean()),
            ]

            def split(cache, mode=mode):
                if mode == "delayed":
                    return cache
                return [(a[:, :, :-1], b[:, :, :-1]) for a, b, *_ in cache]

            prompts = (
                questions[:2]
                if mode == "delayed"
                else [([questions[0][0][-1]], questions[0][1])]
            )
            targets = panel(model, tok, split(kv), prompts)
            result = {
                "teacher": metrics(model, tok, split(kv), targets),
                "control": metrics(model, tok, split(layers), targets),
            }
            for ridge in [0.1, 0.01, 0.001, 0.0001]:
                dv = causal.solve(reg, ridge)
                result[str(ridge)] = metrics(
                    model, tok, split(causal.modify(layers, dv)), targets
                )
            rows.append({"ix": ix, "mode": mode, "info": info, "results": result})
            print("dev", ix, mode, n, info[:3])
            del kv, obs, layers
    dest = DATA / f.job
    dest.mkdir(exist_ok=True)
    (dest / f"{f.shard}.json").write_text(json.dumps(rows))


def report(job):
    records = [
        r
        for i in range(16)
        for r in json.loads((DATA / job / f"{i}.json").read_bytes())
    ]
    res = {}
    for mode in ["delayed", "prompt"]:
        rs = [r for r in records if r["mode"] == mode]
        profile = torch.tensor([r["info"] for r in rs])
        qt = torch.quantile(profile, torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0]), dim=0)
        print(mode, qt)
        summary = {}
        for k in rs[0]["results"]:
            a = torch.tensor([r["results"][k] for r in rs]).flatten(0, 1)
            summary[k] = [a[:, 0].mean().item(), *a[:, 1:].sum(0).tolist()]
            print(k, *[round(v, 5) for v in summary[k]])
        res[mode] = {"summary": summary, "quantiles": qt.tolist()}
    (HERE / "results" / f"{job}.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        run(int(sys.argv[1]))
