"""Round-trip on previously produced development packets, without loading Qwen."""

import json
import sys

import torch
from ans185 import ans_tables, unwire185, wire185
from panel176 import size
from shared185 import f, folder, predecessor
from trial176 import equal


def frequency(calib):
    counts = calib["counts"].double().reshape(-1, 256)
    prob = counts + 3.0
    prob = prob / prob.sum(-1, True)
    # Largest remainders produce an exact 12-bit table with no empty bins.
    x = prob * 3840
    freq = x.floor().int() + 1
    miss = 4096 - freq.sum(1)
    ranking = (x - x.floor()).argsort(dim=1, descending=True, stable=True).argsort(1)
    freq += ranking < miss[:, None]
    assert (freq > 0).all() and (freq.sum(-1) == 4096).all()
    return freq.short()


def setup(obj):
    calib = torch.load(folder("1024264") / "stats.pt", weights_only=True)
    obj.params["center"] = calib["center"]
    obj.params["enc"], obj.params["dec"] = ans_tables(frequency(calib))


@torch.inference_mode()
def check(job):
    obj = predecessor(None, None)
    setup(obj)
    rows = []
    for path in sorted(folder(job).glob(f"{f.shard}-*.pt")):
        row = torch.load(path, weights_only=True)
        wire, block = row["packet"]
        inner = obj.inner_packet((wire, block))
        n = row["n"]
        t = f.seconds()
        out = wire185(obj, inner)
        t2 = f.seconds()
        other = unwire185(obj, out)
        t3 = f.seconds()
        assert equal(inner, other)
        raw = 147456 * n
        base = size((wire, block))
        cost = size((out, block))
        info = {
            "tag": row["tag"],
            "n": n,
            "old": base,
            "new": cost,
            "ratio": raw / cost,
            "delta": (base - cost) / n,
            "encode": t2 - t,
            "decode": t3 - t2,
            "ok": True,
        }
        rows.append(info)
        print(
            "wire",
            row["tag"],
            n,
            round(raw / cost, 2),
            round((base - cost) / n, 2),
            round(t2 - t, 3),
            round(t3 - t2, 3),
        )
    assert rows
    (folder() / f"wire-{f.shard}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    check(sys.argv[1])
