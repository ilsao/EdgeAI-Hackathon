"""Calibrate a fixed selector on unlabeled passages. Report answers to *unused* questions by agreement only."""

import json
import sys

import torch
from fd import f, size
from marginal import HERE, folder
from probe import evaluate
from shared185 import OLD
from training import examples


def variants(maps):
    yield "consistent", maps["abs"] * 0
    yield "abs", maps["abs"]
    yield "rms", maps["rms"]
    yield "blend", (maps["abs"] + maps["rms"]) * 0.25


@torch.inference_mode()
def test(job, start, count):
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = f.codec(OLD.parent / "refine198/compress.py", 1, model, tok)
    prior = obj.params["delta"]
    maps = torch.load(folder(job) / "offsets.pt", weights_only=True)
    output = []
    for i, (prefix, suffixes) in enumerate(
        examples(tok, f.shard, start + count, seed=772361)
    ):
        if i < start:
            continue
        torch.cuda.reset_peak_memory_stats()
        begin = f.seconds()
        ids = torch.tensor([prefix], device="cuda")
        _, kv, q = f.prefill(model, ids, 32)
        doc = {"input_ids": ids, "context_length": ids.numel()}
        raw = {}
        # No future suffix is passed to the candidate or used to determine its decisions.
        for name, delta in variants(maps):
            obj.params["delta"] = prior + delta.cuda().to(prior.dtype)
            packet = obj.compress(kv, q, doc)
            assert not packet[2]
            live = obj.decompress(packet)
            cost = size(packet)
            assert cost * 1851 <= 1474560 * ids.numel()
            inner = obj.inner_packet(packet)
            present = obj.finalize.__globals__["groups"](inner) == 1
            if name == "consistent":
                original = present
            raw[name] = (
                evaluate(model, live, suffixes),
                cost,
                int((present & ~original).sum()),
                int(present.sum()),
            )
            del packet, inner, live
        obj.params["delta"] = prior
        y = evaluate(model, kv, suffixes)
        arms = {}
        for name, (z, cost, replaced, total) in raw.items():
            kl = (y.exp() * (y - z)).sum(1)
            match = (y.argmax(-1) == z.argmax(-1)).long()
            top = y.topk(2, dim=1).indices
            gap = (z.gather(1, top) - y.gather(1, top)).diff(dim=1).abs().view(-1)
            arms[name] = {
                "kl": kl.tolist(),
                "match": match.tolist(),
                "gap": gap.tolist(),
                "cost": cost,
                "replaced": replaced,
                "pq": total,
            }
        assert not f.hooks(model)
        out = {
            "n": len(prefix),
            "arms": arms,
            "time": f.seconds() - begin,
            "peak": torch.cuda.max_memory_allocated() / 2**30,
        }
        output.append(out)
        print(i, len(prefix), round(out["time"], 2), round(out["peak"], 2), flush=True)
        del kv, q
    assert len(output) == count
    (folder(f.job) / f"alloc{f.shard}.json").write_text(
        json.dumps(output, allow_nan=False)
    )


def report(job):
    data = [
        r
        for i in range(16)
        for r in json.loads((folder(job) / f"alloc{i}.json").read_bytes())
    ]
    n = len(data)
    report = {
        "job": job,
        "prefixes": n,
        "max_peak": max(x["peak"] for x in data),
        "arms": {},
    }
    indices = torch.randint(
        n, (10000, n), generator=torch.Generator().manual_seed(89293)
    )

    def stack(name, key):
        return torch.tensor([x["arms"][name][key] for x in data], dtype=torch.float64)

    for name in data[0]["arms"]:
        cost = stack(name, "cost")
        result = {
            "ratio": sum(x["n"] * 147456 for x in data) / cost.sum().item(),
            "minimum": float(
                (torch.tensor([x["n"] * 147456.0 for x in data]) / cost).min()
            ),
            "swap": float(stack(name, "replaced").sum() / stack(name, "pq").sum()),
        }
        for desc, sl in [
            ("all", slice(None)),
            ("choice", slice(0, 3)),
            ("text", slice(3, None)),
        ]:
            kl = stack(name, "kl")[:, sl]
            diff = kl - stack("consistent", "kl")[:, sl]
            gap = stack(name, "gap")[:, sl]
            match = stack(name, "match")[:, sl]
            base = stack("consistent", "match")[:, sl]
            result[desc] = {
                "kl": float(kl.mean()),
                "paired": torch.quantile(
                    diff.mean(1)[indices].mean(1),
                    torch.tensor([0.025, 0.975], dtype=torch.float64),
                ).tolist(),
                "gap": float(gap.mean()),
                "match": int(match.sum()),
                "n": match.numel(),
                "gained": int((match > base).sum()),
                "lost": int((match < base).sum()),
            }
        print(name, result)
        report["arms"][name] = result
    (HERE / "results/allocation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        report(sys.argv[2])
