"""Dev-only accounting against fit176. No model inference or validation data."""

import json
import sys
import zlib

import numpy as np
import torch
from edgefit import HERE, f, folder
from panel176 import size
from shared185 import folder as previous
from shared185 import predecessor
from trade185 import codec
from trial176 import equal


def entropy(c):
    c = np.bincount(c.numpy().view("uint8").reshape(-1)).astype(float)
    return float((c * (np.log2(c.sum()) - np.log2(c.clip(1)))).sum() / 8)


def directions(edge, s, pred, n, rotary):
    x = pred.float().clone()
    pos = torch.tensor([0, 1, 2, 3, n - 4, n - 3, n - 2, n - 1])
    x[:, 0] = rotary(x[:, 0], pos)
    y = edge.float()
    m = (
        ((x * y).sum(-1, True) / x.square().sum(-1, True).clamp_min(1.0e-12))
        .clamp(-65000, 65000)
        .half()
    )
    out = (x * m).round().clamp(-127, 127).to(torch.int8)
    simple = (x / s.float()).round().clamp(-127, 127).to(torch.int8)
    return edge - out, edge - simple, m


def z(x):
    return len(zlib.compress(x.contiguous().numpy().tobytes(), 1))


def pack(x):
    plain = x.contiguous().numpy().tobytes()
    h = zlib.compressobj(1, zlib.DEFLATED, 15, 8, zlib.Z_HUFFMAN_ONLY)
    return len(h.compress(plain) + h.flush())


def paths(count):
    for tag in ["race", "delayed", "prompt"]:
        found = [
            p
            for j in ["1024266", "1024571"]
            for p in sorted(previous(j).glob(f"{f.shard}-{tag}-*.pt"))
        ]
        for p in found[:count]:
            yield torch.load(p, map_location="cpu", weights_only=True)


def setup(job):
    old = predecessor(None, None)
    obj = codec(None, None)
    pred = torch.load(folder(job) / "predictor.pt", weights_only=True)
    return old, obj, pred


@torch.inference_mode()
def run(job):
    torch.set_num_threads(4)
    old, obj, pred = setup(job)
    g = obj.finalize.__globals__
    table = []
    for row in paths(3):
        n = row["n"]
        packet = row["packet"]
        data = old.inner_packet(packet)
        a, b = data
        ((fields, (codes, _step)), (_idx, det, _ss)) = a
        _counts, e, s, mask, _k, _v, _gains = fields
        wire = g["wire185"](obj, data)
        assert equal(data, g["unwire185"](obj, wire))
        cost = size((wire, packet[1]))
        tag = row["tag"]
        d, simple, m = directions(e, s, pred, n, g["rotary"])
        tail = d[:, :, :, 3:].contiguous()
        before = wire[1][1][1].nbytes
        target = 147456 * n / 185
        x = np.unpackbits(
            np.frombuffer(zlib.decompress(mask.numpy()), np.uint8)
        ).reshape(288, n)
        p = x.mean(1)
        mh = (
            -n
            * (
                p * np.log2(p.clip(1e-12)) + (1 - p) * np.log2((1 - p).clip(1e-12))
            ).sum()
            / 8
        )
        cl = wire[6][1].nbytes
        dl = wire[8][1].nbytes
        pq = sum(t.nbytes for t in wire[3])
        r = {
            "cost": cost,
            "miss": cost - target,
            "mask": mask.nbytes,
            "mask_iid": mh,
            "before": before,
            "delta": z(tail) + m.nbytes,
            "simple": z(simple[:, :, :, 3:]),
            "entropy": entropy(tail) + m.nbytes,
            "zip": pack(tail) + m.nbytes,
            "pq": pq,
            "side": cl,
            "side_entropy": entropy(codes),
            "detail": dl,
            "detail_entropy": entropy(det),
            "block": size(packet[1]),
            "seed": wire[3][0].nbytes,
            "main": z(d[:, :, :, :3]),
            "head": sum(t[1].nbytes for t in wire[1][0]),
            "steps": wire[4].nbytes,
            "offset": size(b),
        }
        table.append({"tag": tag, "n": n, "data": r})
        print(tag, n, round(r["miss"] / n, 2), round((r["before"] - r["zip"]) / n, 2))
    (folder() / f"account{f.shard}.json").write_text(json.dumps(table))


def report(job):
    rows = [
        r
        for j in range(16)
        for r in json.loads((folder(job) / f"account{j}.json").read_bytes())
    ]
    stats = {"job": job}
    for tag in ["race", "delayed", "prompt"]:
        group = [r for r in rows if r["tag"] == tag]
        stats[tag] = {
            k: sum(r["data"][k] for r in group) / sum(r["n"] for r in group)
            for k in group[0]["data"]
        }
    print(stats)
    (HERE / "results/accounting.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        run(sys.argv[1])
