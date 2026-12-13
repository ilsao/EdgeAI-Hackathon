"""Check dev KV and activation decisions against the research implementation."""

import json

import torch
from cross_dev import cross_layers
from cross_fit import unpack
from cross_train import folder
from detail_dev import loc as detail
from fd import f, items, load, scores_row, size
from make import HERE, SUB, digest
from mc import DATA
from replay_dev import loc as prior
from select_dev import insert, read_choice, transfer_tests
from trial176 import equal


def examples():
    group = list(items("delay", 1)) + list(items("direct", 2))
    row = next(
        r
        for i in range(16)
        for r in json.loads(detail("1025978", i).read_bytes())
        if r["tag"] == "race" and r["changed"]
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
    lock = json.loads((HERE / "tangent199.json").read_bytes())
    cfg = json.loads((HERE / "release.json").read_bytes())
    assert all(digest(SUB / "tangent199" / k) == v for k, v in lock.items())
    model, tok = load()
    enc = f.codec(SUB / "tangent199/compress.py", 1, model, tok)
    dec = f.codec(SUB / "tangent199/compress.py", 1, None, None)
    ref = f.codec(SUB / "spectrum197/compress.py", 1, model, tok)
    assert cfg["direct"] == "prior" and cfg["delayed"] == "consistent"
    ab = unpack(torch.load(folder("1026875") / "cross.pt", weights_only=True))
    normal = ref.importance
    plain = ref.params["delta"]
    from allocation import variants
    from marginal import folder as output

    maps = torch.load(output(cfg["allocation_job"]) / "offsets.pt", weights_only=True)
    directed = plain + dict(variants(maps))[cfg["allocation"]].to(plain)
    checks = []
    for tag, i, ids in examples():
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, 32)
        info = {"input_ids": ids, "context_length": n}
        stored = enc.compress(kv, q, info)
        packet = enc.finalize.__globals__["expand_fields"](stored)
        if tag == "choice":
            ref.importance = normal
        else:
            row = scores_row(tag, i, ids)
            ref.importance = lambda *args, row=row: row["scores"].cuda()
        ref.params["delta"] = plain if packet[2] else directed
        old = ref.compress(kv, q, info)
        assert equal(packet[1:], old[1:])
        data = ref.inner_packet(old)
        expected = ref.decompress(old)
        assert equal(dec.inner_packet(packet), data)
        assert size(stored) < size(old)
        active = 0
        if not old[2] and old[1] is not None:
            g = ref.finalize.__globals__
            normal_wire, chosen = read_choice(packet[0])
            assert equal(normal_wire, old[0])
            pred = cross_layers(ref, data, expected, ab)
            rules = transfer_tests(
                kv,
                expected,
                pred,
                g["future_queries"](ref, kv, ids),
                g["readbacks"](ref, kv, ids),
            )
            assert torch.equal(chosen, rules["consistent"])
            active = int(chosen.sum())
            expected = insert(expected, pred, chosen)
            del pred, normal_wire
        else:
            assert equal(packet[0], old[0])
        assert size(packet) * 1851 <= n * 1474560
        del kv, q, data
        actual = dec.decompress(stored)
        check = {
            "tag": tag,
            "n": n,
            "equal": equal(expected, actual),
            "direct": packet[2],
            "extra": len(packet) == 4,
            "active": active,
            "saved": size(old) - size(stored),
            "ratio": n * 147456 / size(stored),
        }
        checks.append(check)
        print(check)
        del expected, actual, old, packet, stored
        assert not f.hooks(model)
        assert all(p.grad is None for p in model.parameters())
    (HERE / "results/parity.json").write_text(
        json.dumps({"job": f.job, "lock": lock, "cases": checks}, indent=2) + "\n"
    )
    assert all(r["equal"] for r in checks) and len(checks) == 6


if __name__ == "__main__":
    main()
