"""Calibration for lossless predictive coding. No development or validation inputs."""

import sys
import zlib

import torch
from panel176 import size
from shared185 import common_model, f, folder, predecessor, write
from training import examples


def data(obj, kv, ids, queries):
    # The ordinary fit176 reconstruction is the sole target for lossless coding.
    packet = obj.compress(
        kv, queries, {"input_ids": ids, "context_length": ids.numel()}
    )
    (
        (((counts, e, s, mask, k, v, g), (_codes, step)), (_idx, _detail, scale)),
        offset,
    ) = obj.inner_packet(packet)
    groups = torch.repeat_interleave(torch.arange(288), torch.tensor(counts).flatten())
    gains = torch.frombuffer(bytearray(zlib.decompress(g.numpy())), dtype=torch.uint8)
    symbols = torch.cat([k, v, gains[:, None]], 1)
    bins = symbols.long() + groups[:, None] * (256 * 15) + torch.arange(15) * 256
    hist = torch.bincount(bins.flatten(), minlength=288 * 15 * 256).reshape(
        288, 15, 256
    )
    return hist, e, (packet, ids.numel(), symbols, groups, s, step, scale, offset, mask)


def deflate(x):
    return len(zlib.compress(x.contiguous().numpy().tobytes(), 1))


def assess(row, centroid, probs):
    (wire, _), n, codes, groups, s, step, scale, offset, mask = row
    e = wire[0][0][0][1]
    plain = (
        torch.frombuffer(
            bytearray(zlib.decompress(e[1].numpy())), dtype=torch.int8
        ).view(36, 2, 8, 8, 128)
        if e[0]
        else e[1]
    )
    a, b = plain.split([3, 5], 3)
    delta = a - centroid
    delta2 = plain.clone()
    delta2[:, :, :, :3] = delta
    loss = -probs[groups[:, None], torch.arange(15), codes.long()].log2().sum(0) / 8
    extra = torch.cat([s.flatten(), step.flatten(), scale.flatten()])
    planes = extra.view(torch.uint8).view(-1, 2).T
    return {
        "n": n,
        "wire": size(wire),
        "edge": e[1].nbytes,
        "headDelta": deflate(delta),
        "tail": deflate(b),
        "delta_all": deflate(delta2),
        "pq": codes[:, :14].nbytes,
        "conditional": float(loss[:14].sum()),
        "gains": wire[0][0][0][-1].nbytes,
        "gains_conditional": float(loss[-1]),
        "scales": extra.nbytes,
        "planes": deflate(planes),
        "offset": offset[0].nbytes,
        "offset_z": deflate(offset[0]),
        "mask": mask.nbytes,
    }


@torch.inference_mode()
def run(num):
    model, tok = common_model()
    obj = predecessor(model, tok)
    examples0 = examples(tok, f.shard, num + 1, seed=485570)
    hists = []
    edges = []
    for i, (prefix, _) in enumerate(examples0):
        ids = torch.tensor([prefix], device="cuda")
        _, kv, q = f.prefill(model, ids, 32)
        hist, e, row = data(obj, kv, ids, q)
        if i < num:
            hists.append(hist)
            edges.append(e[:, :, :, :3])
        print("calibration", i, len(prefix), size(row[0]))
        del kv, q
    center = torch.stack(edges).float().median(0).values.to(torch.int8)
    counts = torch.stack(hists).sum(0)
    prob = counts.float() + 3.0
    prob /= prob.sum(-1, True)
    sample = assess(row, center, prob)
    print(sample)
    torch.save((center, counts.int(), sample), folder() / f"{f.shard}.pt")
    if not f.shard:
        raw = torch.load(
            f.ROOT / "highrate/submissions/fit176/assets.pt",
            map_location="cpu",
            weights_only=True,
        )
        print(
            "asset",
            [(k, tuple(v.shape), str(v.dtype), v.nbytes) for k, v in raw.items()],
        )


def report(job):
    rows = [torch.load(folder(job) / f"{i}.pt", weights_only=True) for i in range(16)]
    edges, hists, stats = zip(*rows)
    center = torch.stack(edges).float().median(0).values.to(torch.int8)
    counts = torch.stack(hists).sum(0)
    prob = counts.float() + 3
    prob /= prob.sum(-1, True)
    bits = -(counts * prob.log2()).sum((0, -1)) / (counts.sum((0, -1))).clamp_min(1)
    torch.save({"center": center, "counts": counts.int()}, folder(job) / "stats.pt")
    n = sum(x["n"] for x in stats)
    report0 = {k: sum(r[k] for r in stats) / n for k in stats[0]}
    write(
        job,
        {
            "calibration": job,
            "bits_per_symbol": bits.tolist(),
            "holdout_bytes_per_token": report0,
        },
    )


if __name__ == "__main__":
    report(sys.argv[2]) if sys.argv[1] == "report" else run(int(sys.argv[2]))
