"""Check dev KV and activation decisions against the research implementation."""

import json

import torch
from detail_dev import loc as detail
from displace import refresh
from fd import f, items, load, scores_row, size
from make import HERE, SUB, digest
from mc import DATA
from replay_dev import loc as prior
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
    lock = json.loads((HERE / "residual202.json").read_bytes())
    cfg = json.loads((HERE / "release.json").read_bytes())
    assert all(digest(SUB / "residual202" / k) == v for k, v in lock.items())
    model, tok = load()
    enc = f.codec(SUB / "residual202/compress.py", 1, model, tok)
    dec = f.codec(SUB / "residual202/compress.py", 1, None, None)
    assert cfg["direct"] in ("reference", "batch", "cap48")
    import sys

    sys.path.insert(0, str(HERE.parent / "timing"))
    from speed import apply_speed

    temp = f.tmp
    (temp / "compress.py").write_text(
        apply_speed((SUB / "refine198/compress.py").read_text(), cfg["direct"])
    )
    (temp / "assets.pt").symlink_to(SUB / "refine198/assets.pt")
    ref = f.codec(temp / "compress.py", 1, model, tok)
    normal = ref.importance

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
        assert equal(packet[:3], old[:3])
        if not old[2]:
            assert len(packet) == 4 and tag != "choice"
            arm, expected, b, info = next(
                refresh(
                    ref,
                    kv,
                    ref.decompress(old),
                    row["scores"].cuda(),
                    data,
                    old,
                    [cfg["delayed"]],
                )
            )
            assert arm == cfg["delayed"] and b == size(stored)
            active = len(packet[3][0])
            assert (
                active and info["fits"] and abs(active / n - info["changed"]) < 1.0e-9
            )
        else:
            assert equal(packet, old)
            expected = ref.decompress(old)
            assert size(stored) < size(packet)
        assert size(stored) * 1750 <= n * 1474560
        del kv, q, data
        actual = dec.decompress(stored)
        check = {
            "tag": tag,
            "n": n,
            "equal": equal(expected, actual),
            "direct": packet[2],
            "extra": packet[2] and len(packet) == 4,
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
