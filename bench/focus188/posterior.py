"""Transfer information from the pattern of transmitted PQ rows to unobserved rows."""

import sys

import torch
from fd import ROOT, codec, f, inner, run, size
from probe185 import groups
from training import examples


def describe(obj, payload, mask):
    g = obj.finalize.__globals__
    z = g["normalized"](obj, payload[0][0][1])
    m = (mask.flatten(0, 1).T > 0).float()
    x = torch.cat([m, z, z[:, :128].roll(1, 0), z[:, :128].roll(-1, 0)], -1)
    sd, avg = torch.std_mean(x[4:-4], 0, keepdim=True)
    return ((x - avg) / sd.clamp_min(0.10)).clamp(-5, 5)


def folder(job=None):
    d = ROOT / str(job or f.job)
    d.mkdir(exist_ok=True, parents=True)
    return d


@torch.inference_mode()
def train(count):
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = codec(model, tok)
    g = obj.finalize.__globals__
    xx = torch.zeros(800, 800, device="cuda")
    xy = torch.zeros(36, 800, 2048, device="cuda")
    yy = torch.zeros(36, 2048, device="cuda")
    for i, (seq, _) in enumerate(examples(tok, f.shard, count, seed=772361)):
        ids = torch.tensor([seq], device="cuda")
        _, kv, q = f.prefill(model, ids, 32)
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": len(seq)})
        payload = obj.inner_packet(packet)
        mask = groups(payload)
        rec = obj.recover(payload)
        x = describe(obj, payload, mask)[4:-4]
        xx += x.T @ x
        pos = torch.arange(len(seq), device="cuda")[4:-4]
        for j, ((k, v), (kh, vh, _m)) in enumerate(zip(kv, rec)):
            err = torch.cat(
                [
                    g["deproject"](k[0, :, 4:-4].float() - kh[0, :, 4:-4].float(), pos),
                    v[0, :, 4:-4].float() - vh[0, :, 4:-4].float(),
                ]
            )
            y = (err @ obj.params["basis"][j].float()) / obj.params["rms"][j, :, None]
            y = y.transpose(0, 1).flatten(1).clamp(-5, 5)
            xy[j] += (x.T.bfloat16() @ y.bfloat16()).float()
            yy[j] += y.square().sum(0)
        print(i, ids.numel(), round(float(xx[5, 5]), 1))
        del rec, kv, q, packet
    torch.save((xx.cpu(), xy.cpu(), yy.cpu()), folder() / f"moments{f.shard}.pt")


def fit(job):
    raw = []
    for shard in range(16):
        a = torch.load(
            folder(job) / f"moments{shard}.pt", map_location="cuda", weights_only=True
        )
        if not shard:
            raw = a
        else:
            for x, y in zip(raw, a):
                x += y
    xx, xy, yy = raw
    for name, begin, end in [
        ("joint", 0, 800),
        ("layout", 0, 288),
        ("neighbors", 288, 800),
    ]:
        gram = xx[begin:end, begin:end]
        design = xy[:, begin:end].transpose(0, 1).flatten(1)
        l = torch.linalg.cholesky(
            gram
            + 0.07 * gram.diagonal().mean() * torch.eye(len(gram), device=gram.device)
        )
        b = torch.linalg.solve_triangular(l, design, upper=False)
        w, u = torch.linalg.eigh(b @ b.T)
        proj = u[:, -48:].flip(1)
        a = torch.linalg.solve_triangular(l.T, proj, upper=True)
        decoder = (proj.T @ b).view(48, 36, 2048).transpose(0, 1).contiguous()
        scale = decoder.abs().amax(-1, True).clamp_min(1.0e-5) / 127
        codes = (decoder / scale).round().clamp(-127, 127).to(torch.int8)
        print(name, float(w[-48:].sum() / yy.sum()), float(w.sum() / yy.sum()))
        torch.save(
            (begin, end, a.cpu().contiguous(), codes.cpu(), scale.cpu()),
            folder(job) / f"{name}.pt",
        )


def posterior(obj, rec, features, mask, model, alpha, beta):
    a, b, proj, code, scale = model
    z = (features[:, a:b] @ proj).bfloat16()
    mat = (code.float() * scale).bfloat16()
    pos = torch.arange(len(features), device=features.device)
    out = []
    for i, (k, v, m) in enumerate(rec):
        y = (z @ mat[i]).float().view(-1, 16, 128).transpose(0, 1)
        dx = (y * obj.params["rms"][i, :, None]) @ obj.params["inverse"][i].float()
        weight = torch.where(mask[i] == 0, alpha, torch.where(mask[i] == 1, beta, 0.0))
        dk = obj.finalize.__globals__["rotary"](dx[:8], pos)
        out.append(
            (
                (k.float() + weight[:, :, None] * dk).bfloat16(),
                (v.float() + weight[:, :, None] * dx[8:]).bfloat16(),
                m,
            )
        )
    return out


def test(job, count, stage):
    models = {
        name: torch.load(
            folder(job) / f"{name}.pt", map_location="cuda", weights_only=True
        )
        for name in ("joint", "layout", "neighbors")
    }

    def variants(old, obj, kv, q, ids, row):
        data, wire, rec = inner(old, obj, kv, q, ids, row)
        mask = groups(data)
        x = describe(obj, data, mask)
        for name in ["joint", "layout", "neighbors"]:
            for alpha, beta in [(0.35, 0.35), (0.8, 0.0)]:
                result = posterior(obj, rec, x, mask, models[name], alpha, beta)
                yield name + str(round(100 * alpha)), result, size(wire), {}
                del result

    run(stage, count, variants)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(int(sys.argv[2]))
    elif sys.argv[1] == "fit":
        fit(sys.argv[2])
    else:
        test(sys.argv[2], int(sys.argv[3]), sys.argv[4])
