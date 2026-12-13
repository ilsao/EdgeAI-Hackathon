"""Dev-only comparison of shrinkage and orthogonal transforms for INT2 residuals."""

import json
import sys

import numpy as np
import torch
from panel176 import grade, items, labels, load, size
from shared185 import f, folder
from study185 import fallback_weight
from trade185 import HERE, codec, scores_row


def rotate(x, kind):
    if not kind:
        return x
    k = 32 if kind == 1 else 128
    h = x.new_ones(1, 1)
    while h.shape[-1] < k:
        h = torch.cat([torch.cat([h, h], -1), torch.cat([h, -h], -1)], 0)
    h /= k**0.5
    return (x.reshape(-1, k) @ h).reshape_as(x)


def compact_pair(rec, kv, score, count, kind):
    n = score.size(-1)
    rank = score.clone()
    rank[:, :, :4] = rank[:, :, -4:] = -1
    take = (count * 288 * 74) // 84
    idx = rank.flatten().topk(take, sorted=False).indices.sort().values
    sizes = torch.bincount(idx // (n * 8), minlength=36).tolist()
    h, p = (idx // n) % 8, idx % n
    parts = []
    start = 0
    for length, src, dest in zip(sizes, kv, rec):
        pos = slice(start, start + length)
        parts.append(
            torch.stack(
                [
                    x[0, h[pos], p[pos]].float() - y[0, h[pos], p[pos]].float()
                    for x, y in zip(src, dest)
                ],
                1,
            )
        )
        start += length
    x = torch.cat(parts).reshape(take, 2, 4, 32)
    x = rotate(x, kind)
    step = x.square().mean(-1, True).sqrt().clamp_min(1e-6)
    for _ in range(4):
        q = (x / step + 1.5).round().clamp(0, 3) - 1.5
        step = ((x * q).sum(-1, True) / q.square().sum(-1, True)).clamp_min(1e-7)
    step = step.half()
    q = (x / step + 1.5).round().clamp(0, 3).byte()
    return (
        idx.int().cpu(),
        (q[..., 0::4] + 4 * q[..., 1::4] + 16 * q[..., 2::4] + 64 * q[..., 3::4]).cpu(),
        step.cpu(),
    )


def compact_add(layers, block, kind):
    ix, data, step = block
    n = layers[0][0].size(2)
    ends = np.searchsorted(ix.numpy(), np.arange(37) * 8 * n)
    idx = ix.cuda().long()
    h, p = (idx // n) % 8, idx % n
    v = data.cuda()
    q = torch.stack([v % 4, (v // 4) % 4, (v // 16) % 4, v // 64], -1).flatten(-2)
    delta = ((q.float() - 1.5) * step.cuda()).flatten(-2)
    delta = rotate(delta.reshape(-1, 2, 4, 32), kind).flatten(-2)
    for i, pair in enumerate(layers):
        sl = slice(ends[i], ends[i + 1])
        for j, x in enumerate(pair[:2]):
            x[0, h[sl], p[sl]] = (x[0, h[sl], p[sl]].float() + delta[sl, j]).bfloat16()
    return layers


def plans(stage):
    return [
        ("lift185", 0, (1.0, 1.0)),
        ("soft", 0, (0.6, 0.6)),
        ("key", 0, (0.55, 1.0)),
        ("value", 0, (1.0, 0.55)),
        ("strong", 0, (1.2, 1.2)),
        ("had32", 1, (1.0, 1.0)),
        ("had128", 2, (1.0, 1.0)),
    ]


def update(obj, kv, ids, q, row, plans):
    g = obj.finalize.__globals__
    old = obj.previous
    data = old.inner_packet(row["packet"])
    n = ids.numel()
    wire = g["wire185"](obj, data)
    count = fallback_weight(n, wire)
    if count < 3 or row["weight"] >= 0.5:
        obj.importance = lambda *_: row["scores"].cuda()
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
        if packet[2]:
            for name, _, _ in plans:
                yield name, obj.decompress(packet), size(packet), 0
            return
        data = obj.inner_packet(packet)
        wire = packet[0]
        count = fallback_weight(n, wire)
        assert count > 0
    rec = obj.recover(data)
    probe = g["future_queries"](obj, kv, ids)
    score = g["pair_options"](rec, kv, probe)["balanced"]
    selected = compact_pair(rec, kv, score, count, 0)
    for name, kind, weights in plans:
        idx, codes, scale = (
            selected if kind == 0 else compact_pair(rec, kv, score, count, kind)
        )
        block = (
            idx,
            codes,
            (scale.float() * torch.tensor(weights)[None, :, None, None]).half(),
        )
        result = compact_add(
            [(k.clone(), v.clone(), m) for k, v, m in rec], block, kind
        )
        cost = size((wire, block, False))
        assert cost * 1851 <= 1474560 * n
        yield name, result, cost, count
        del result


@torch.inference_mode()
def run(stage):
    model, tok = load()
    obj = codec(model, tok)
    from shared185 import predecessor

    obj.previous = predecessor(None, None)
    rows = []
    nrows = 5 if stage == "screen" else 15
    for tag, ix, ids in items("delay", nrows):
        t = f.seconds()
        row = scores_row(tag, ix, ids)
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, 32)
        gold = labels(model, tok, tag, ix, kv, ids)
        result = {}
        for name, layers, cost, num in update(obj, kv, ids, q, row, plans(stage)):
            result[name] = {
                "metrics": grade(model, tok, tag, layers, gold),
                "size": cost,
                "rows": num,
            }
            del layers
        rows.append({"tag": tag, "ix": ix, "n": n, "data": result})
        print(tag, ix, n, round(f.seconds() - t, 2), flush=True)
        del row, kv, q, gold
    (folder() / f"{stage}-{f.shard}.json").write_text(json.dumps(rows, allow_nan=False))


def report(stage, job):
    rows = [
        r
        for i in range(16)
        for r in json.loads(
            (
                folder(job.split(",")[i // 8 if "," in job else 0])
                / f"{stage}-{i}.json"
            ).read_bytes()
        )
    ]
    summary = {}
    for tag in ("race", "delayed"):
        group = [r for r in rows if r["tag"] == tag]
        assert len(group) == (80 if stage == "screen" else 240)
        summary[tag] = {}
        for name, _, _ in plans(stage):
            totals = [r["data"][name] for r in group]
            metrics = torch.tensor(
                [r["metrics"] for r in totals], dtype=torch.float64
            ).reshape(-1, 4)
            summary[tag][name] = {
                "metrics": metrics.mean(0).tolist(),
                "n": len(metrics),
                "ratio": 147456
                * sum(r["n"] for r in group)
                / sum(x["size"] for x in totals),
            }
            if tag == "race":
                summary[tag][name].update(correct=int(metrics[:, 2].sum()))

    def error(k):
        r = summary["race"][k]["metrics"]
        d = summary["delayed"][k]["metrics"]
        return [r[0], 1 - r[1], 1 - r[2], d[0], 1 - d[2], 1 - d[3]]

    weights = [0.1, 0.1, 0.30, 0.20, 0.15, 0.15]
    loss = {
        k: sum(w * x / y for w, x, y in zip(weights, error(k), error("lift185")))
        for k in summary["delayed"]
    }
    print(summary, loss)
    report = {"job": job, "dev": summary, "loss": loss}
    (HERE / (stage + ".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if stage == "screen":
        best = sorted(plans(stage)[1:], key=lambda p: loss[p[0]])[:2]
        (HERE / "top.json").write_text(json.dumps(best, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        run(sys.argv[1])
    else:
        report(*sys.argv[1:3])
