"""Confirm byte and field equality for a single selected allocation. No new answer scores."""

import json
import sys

import torch
from allocation import variants
from compact import verify_pack
from fd import f, size
from marginal import HERE, folder
from shared185 import OLD
from training import examples
from trial176 import equal


@torch.inference_mode()
def test(job, oldjob):
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = f.codec(OLD.parent / "refine198/compress.py", 1, model, tok)
    maps = torch.load(folder(job) / "offsets.pt", weights_only=True)
    prior = obj.params["delta"]
    obj.params["delta"] = prior + dict(variants(maps))["rms"].to(prior)
    out = []
    prev = json.loads((folder(oldjob) / f"alloc{f.shard}.json").read_bytes())
    for i, (prefix, _) in enumerate(examples(tok, f.shard, 32, seed=772361)):
        if i < 24:
            continue
        t = f.seconds()
        ids = torch.tensor([prefix], device="cuda")
        _, kv, q = f.prefill(model, ids, 32)
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": len(prefix)})
        r = prev[i - 24]
        before = size(packet)
        assert (
            not packet[2]
            and before == r["arms"]["rms"]["cost"]
            and r["n"] == len(prefix)
        )
        recovered, after = verify_pack(packet)
        assert after <= before and equal(
            obj.decompress(packet), obj.decompress(recovered)
        )
        print(i, before, after, before - after, round(f.seconds() - t, 2))
        out.append(
            [len(prefix) * 147456, r["arms"]["consistent"]["cost"], before, after]
        )
        del ids, q, kv, packet, recovered
    assert len(out) == 8
    (folder(f.job) / f"compact{f.shard}.json").write_text(json.dumps(out))


def report(j):
    rows = [
        r
        for i in range(16)
        for r in json.loads((folder(j) / f"compact{i}.json").read_bytes())
    ]
    values = torch.tensor(rows, dtype=torch.float64)
    raw, base, pre, post = values.sum(0)
    result = {
        "job": j,
        "n": len(rows),
        "bytes": values.sum(0).long().tolist(),
        "before": float(raw / pre),
        "after": float(raw / post),
        "consistent": float(raw / base),
        "min_ratio": float((values[:, 0] / values[:, 3]).min()),
        "saved_mean": float((pre - post) / len(rows)),
        "wins": int((values[:, 1] > values[:, 3]).sum()),
    }
    assert len(rows) == 128
    print(result)
    (HERE / "results/compact.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test(sys.argv[2], sys.argv[3])
    else:
        report(sys.argv[2])
