"""Check dev KV and activation decisions against the research implementation."""

import json

import torch
from detail_dev import loc as detail
from fd import f, items, load, scores_row, size
from make import HERE, SUB, digest
from mc import DATA
from replay_dev import loc as prior
from select_dev import read_choice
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
    lock = json.loads((HERE / "fusion200.json").read_bytes())
    cfg = json.loads((HERE / "release.json").read_bytes())
    assert all(digest(SUB / "fusion200" / k) == v for k, v in lock.items())
    model, tok = load()
    enc = f.codec(SUB / "fusion200/compress.py", 1, model, tok)
    dec = f.codec(SUB / "fusion200/compress.py", 1, None, None)
    ref = f.codec(SUB / "refine198/compress.py", 1, model, tok)
    assert cfg["direct"] == "prior" and cfg["delayed"] == "fold"
    normal = ref.importance
    from fusion import views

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
        old = ref.compress(kv, q, info)
        data = ref.inner_packet(old)
        assert equal(dec.inner_packet(packet), data)
        assert packet[2] == old[2]
        active = 0
        if not old[2] and old[1] is not None:
            g = ref.finalize.__globals__
            wire, _ = read_choice(old[0])
            normal_wire, chosen = read_choice(packet[0])
            assert equal(normal_wire, wire)
            room = (
                1474560 * n // 1854
                - size((g["pack_exact"](ref, data, None)[0], None))
                - 4864
            )
            arm, expected, b = next(
                views(ref, kv, ids, data, wire, room, old[1], [cfg["delayed"]])
            )
            assert arm == cfg["delayed"] and b == size(stored)
            active = int(chosen.sum())
        else:
            assert equal(packet, old)
            expected = ref.decompress(old)
        assert size(stored) < size(packet)
        assert size(stored) * 1851 <= n * 1474560
        del kv, q, data
        actual = dec.decompress(stored)
        check = {
            "tag": tag,
            "n": n,
            "equal": equal(expected, actual),
            "direct": packet[2],
            "extra": len(packet) == 4,
            "active": active,
            "saved": size(packet) - size(stored),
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
