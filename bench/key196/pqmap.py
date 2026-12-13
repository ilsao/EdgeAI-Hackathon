"""Reduced-rank prediction of value residuals on PQ rows only. Unlabeled calibration."""

import json
import sys
from pathlib import Path

import torch
from fd import codec, f
from thermal_dev import groups
from training import examples


def folder(job):
    d = f.WORK / "key196" / str(job)
    d.mkdir(exist_ok=True, parents=True)
    return d


def common_features(z):
    z = torch.cat([z, z[:, :96].roll(1, 0), z[:, :96].roll(-1, 0)], 1)
    sd, mean = torch.std_mean(z[4:-4], 0)
    return ((z - mean) / sd.clamp_min(0.05)).clamp(-5, 5)


def local_features(k, v, shared, keep):
    def standard(x):
        sd, mean = torch.std_mean(x[:, 4:-4], 1, keepdim=True)
        scale = sd.square().mean(-1, True).sqrt().clamp_min(1.0e-6)
        return ((x - mean) / sd.maximum(0.15 * scale)).clamp(-5, 5), scale

    vc, scale = standard(v.float())
    kc, _ = standard(k.float())
    x = torch.cat((vc, kc, shared.expand(8, -1, -1)), 2)
    m = keep[:, :, None].float()
    mu = (m.transpose(1, 2) @ x) / m.sum(1, True).clamp_min(1)
    return (x - mu) * m, scale


@torch.inference_mode()
def train(count):
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = codec(model, tok)
    g = obj.finalize.__globals__
    xx = torch.zeros((36, 8, 704, 704), device="cuda")
    xy = torch.zeros((36, 8, 704, 128), device="cuda")
    yy = torch.zeros((36, 8), device="cuda")
    for i, (seq, _) in enumerate(examples(tok, f.shard, count, seed=772361)):
        ids = torch.tensor([seq], device="cuda")
        _, kv, q = f.prefill(model, ids, 32)
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": len(seq)})
        data = obj.inner_packet(packet)
        rec = obj.recover(data)
        keep = groups(data) == 1
        z = common_features(g["normalized"](obj, data[0][0][1]))
        pos = torch.arange(len(seq), device="cuda")
        for l, ((k, v, _), (_, orig)) in enumerate(zip(rec, kv)):
            x, scale = local_features(g["rotary"](k[0], pos, True), v[0], z, keep[l])
            y = ((orig[0].float() - v[0].float()) / scale).clamp(-5, 5) * keep[
                l, :, :, None
            ]
            xx[l] += x.transpose(1, 2) @ x
            xy[l] += x.transpose(1, 2) @ y
            yy[l] += y.square().sum((1, 2))
        print(i, len(seq), float(yy.mean()))
        del rec, kv, q, data, packet
    torch.save(
        [a.flatten(0, 1).cpu() for a in [xx, xy, yy]],
        folder(f.job) / f"moments{f.shard}.pt",
    )


def pack(t):
    scale = t.abs().amax(-2, True).clamp_min(1.0e-5) / 127
    return (t / scale).round().clamp(-127, 127).to(
        torch.int8
    ).contiguous().cpu(), scale.half().cpu()


def unpack(pair):
    return [(a.cuda().float() * s.cuda()).unflatten(0, (36, 8)) for a, s in pair]


def fit(job):
    folder_path = folder(job)
    for i in range(16):
        raw = torch.load(
            folder_path / f"moments{i}.pt", weights_only=True, map_location="cuda"
        )
        if i == 0:
            xx, xy, yy = raw
        else:
            for a, t in zip([xx, xy, yy], raw):
                a.add_(t)
    stats = {"job": job}
    for name, d, r in [("joint", 704, 16), ("local", 256, 36), ("latent", 512, 21)]:
        gram = xx[:, :d, :d]
        lam = gram.diagonal(dim1=-1, dim2=-2).mean(-1).clamp_min(1.0) * 0.07 + 1.0
        w = torch.linalg.solve(
            gram + lam[:, None, None] * torch.eye(d, device="cuda"), xy[:, :d]
        )
        c = xy[:, :d].transpose(1, 2) @ w
        val, u = torch.linalg.eigh((c + c.transpose(1, 2)) * 0.5)
        axes = u[:, :, -r:].flip(-1)
        pair = (pack(w @ axes), pack(axes))
        out = folder_path / f"{name}.pt"
        torch.save(pair, out)
        stats[name] = {
            "bytes": out.stat().st_size,
            "explained": float(val[:, -r:].sum() / yy.sum()),
            "full": float(val.sum() / yy.sum()),
        }
        assert stats[name]["bytes"] < 4093000
    print(stats)
    (Path(__file__).parent / "results/pqmap.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(int(sys.argv[2]))
    else:
        fit(sys.argv[2])
