"""Check dev KV and activation decisions against the research implementation."""

import json

import torch
from detail_dev import loc as detail
from fd import f, items, load, scores_row, size
from gain_dev import loc
from make import HERE, SUB, digest
from mc import DATA
from replay_dev import loc as prior
from stop_dev import contrast_gaps
from trial176 import equal


def examples(cfg):
    group = list(items("delay", 1)) + list(items("direct", 2))
    if cfg["direct"] == "prior":
        row = next(
            r
            for i in range(16)
            for r in json.loads(detail("1025978", i).read_bytes())
            if r["tag"] == "race" and r["changed"]
        )
    else:
        _, rule = cfg["direct"].split(".")
        run = json.loads((HERE / "results/stop.json").read_bytes())["job"]
        row = next(
            r
            for i in range(16)
            for r in json.loads(loc(run, i).read_bytes())
            if r["tag"] == "race"
            and r["choices"].get(rule) != r["choices"].get("prior")
        )
    index = row["ix"]
    p = torch.load(DATA / f"prefix{index}.pt", weights_only=True)
    suffix = torch.load(DATA / f"dev{index}.pt", weights_only=True)[row["j"]][0]
    group.append(("choice", index, torch.cat([p, torch.tensor(suffix)])[None].cuda()))
    i, ids = next(
        (i, ids)
        for (_, i, ids), item in zip(
            items("direct", 15),
            json.loads(prior("1026178", f.shard).read_bytes()),
            strict=True,
        )
        if item["improved"]
    )
    group.append(("prompt", i, ids))
    return group


@torch.inference_mode()
def main():
    lock = json.loads((HERE / "key196.json").read_bytes())
    cfg = json.loads((HERE / "release.json").read_bytes())
    assert all(digest(SUB / "key196" / k) == v for k, v in lock.items())
    model, tok = load()
    enc = f.codec(SUB / "key196/compress.py", 1, model, tok)
    dec = f.codec(SUB / "key196/compress.py", 1, None, None)
    ref = f.codec(SUB / "replay195/compress.py", 1, model, tok)
    if cfg["direct"] != "prior":

        def alternate(model, kv, ids, first):
            top, idx = first.topk(2)
            if float(top[0] - top[1]) > 1.5:
                return None
            gap = contrast_gaps(model, kv, ids, first)[cfg["direct"].split(".")[1]]
            return int(idx[1]) if gap < 0 else None

        ref.finalize.__globals__["contrast"] = alternate
    normal = ref.importance
    checks = []
    for tag, i, ids in examples(cfg):
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, 32)
        info = {"input_ids": ids, "context_length": n}
        packet = enc.compress(kv, q, info)
        if tag == "choice":
            ref.importance = normal
        else:
            row = scores_row(tag, i, ids)
            ref.importance = lambda *args, row=row: row["scores"].cuda()
        old = ref.compress(kv, q, info)
        assert equal(packet[1:], old[1:])
        assert equal(dec.inner_packet(packet), ref.inner_packet(old))
        assert size(packet) <= size(old)
        del kv, q
        expected = ref.decompress(old)
        actual = dec.decompress(packet)
        check = {
            "tag": tag,
            "n": n,
            "equal": equal(expected, actual),
            "direct": packet[2],
            "extra": len(packet) == 4,
            "saved": size(old) - size(packet),
            "ratio": n * 147456 / size(packet),
        }
        checks.append(check)
        print(check)
        del expected, actual, old, packet
        assert not f.hooks(model)
        assert all(p.grad is None for p in model.parameters())
    (HERE / "results/parity.json").write_text(
        json.dumps({"job": f.job, "lock": lock, "cases": checks}, indent=2) + "\n"
    )
    assert all(r["equal"] for r in checks) and len(checks) == 6


if __name__ == "__main__":
    main()
