"""Predict a low-rank approximation of residuals using the local sketch and the sparse mask."""

import os
import sys

import torch
from channels import inputs, mask_of, p, rotary

root = p.WORK / "fixed"
dest = root / os.environ["SLURM_ARRAY_JOB_ID"]


def features_context(side, mask):
    code, step = side
    code = code.cuda()
    z = torch.stack((code % 16, code // 16), -1).view(*step.shape, 64)
    z = ((z.float() - 7) * step.cuda()[:, :, None]).flatten(1).clamp(-5, 5)
    sel = mask.flatten(0, 1).T.float()
    return torch.cat(
        (
            z,
            z.roll(1, 0),
            z.roll(-1, 0),
            z.roll(2, 0),
            z.roll(-2, 0),
            z.abs(),
            (sel - 0.15) * 2,
        ),
        -1,
    )


def contextual(layers, side, mask, params, amount):
    feat = features_context(side, mask)
    u = ((feat - params["ctx_mu"]) @ params["ctx_input"].float()).bfloat16()
    pos = torch.arange(len(feat), device=feat.device)
    n = len(pos)
    for i, (k, v, m) in enumerate(layers):
        coeff = params["ctx_axis"][i] * params["ctx_step"][i]
        d = (
            (u @ coeff.reshape(-1, coeff.size(-1)).bfloat16().T)
            .view(n, 16, 128)
            .transpose(0, 1)
        )
        ds = (d.float() * params["rms"][i, :, None]) @ params["inverse"][i].float()
        use = (~mask[i, :, 4:-4, None]).float()
        k[0, :, 4:-4].add_(rotary(ds[:8, 4:-4], pos[4:-4]) * use * (amount * 0.70))
        v[0, :, 4:-4].add_(ds[8:, 4:-4] * use * (amount * 0.85))
    return layers


@torch.inference_mode()
def collect():
    inputs()
    model = p.load_model()
    obj = p.codec(
        p.ROOT / "highrate/submissions/blend/compress.py", 1, model, p.tokenizer()
    )
    dest.mkdir(exist_ok=True, parents=True)
    xlist, ylist = [], []
    for j in p.examples:
        ids = torch.load(p.tmp / f"prefix{j}", weights_only=True)[None].cuda()
        n = ids.numel()
        _, kv, q = p.prefill(model, ids, 32)
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
        idx = torch.linspace(5, n - 6, 512, device="cuda").long()
        mask = mask_of(packet)
        feat = features_context(packet[1], mask)[idx]
        xlist.append(feat.half().cpu())
        code, step = packet[1]
        code = code.cuda()[idx]
        z = torch.stack([code % 16, code // 16], -1).view(len(idx), -1, 64)
        z = ((z.float() - 7) * step.cuda()[idx, :, None]).flatten(1)
        reduced = (z * obj.params["sigma"]).bfloat16()
        ys = []
        for i, (k, v) in enumerate(kv):
            x = torch.cat((rotary(k[0, :, idx], idx, True), v[0, :, idx].float()))
            x -= obj.params["mean"][i, :, None]
            y = (x @ obj.params["basis"][i].float()) / obj.params["rms"][i, :, None]
            expected = (
                (reduced @ obj.params["map"][i].T)
                .view(len(idx), 16, 128)
                .transpose(0, 1)
            )
            ys.append((y - expected).transpose(0, 1).bfloat16())
        ylist.append(torch.stack(ys, 1).cpu())
        print("sampled", j, n)
        del kv, packet, q, ys
    torch.save((torch.cat(xlist), torch.cat(ylist)), dest / f"{p.idx}.pt")


@torch.inference_mode()
def fit(source):
    dest.mkdir(exist_ok=True, parents=True)
    files = [
        torch.load(root / source / f"{i}.pt", weights_only=True, mmap=True)
        for i in range(16)
    ]
    x = torch.cat([s[0] for s in files]).cuda().float()
    mu = x.mean(0)
    x -= mu
    n, d = x.shape
    assert n == 65536
    cov = x.T @ x / n
    chol = torch.linalg.cholesky(cov + torch.eye(d, device=x.device) * 0.35)
    full = torch.empty((d, 36, 2048), device="cuda")
    total = 0
    for layer in range(36):
        y = torch.cat([s[1][:, layer] for s in files]).reshape(n, -1).cuda()
        total += y.float().square().sum() / n
        full[:, layer] = (x.bfloat16().T @ y).float() / n
    white = torch.linalg.solve_triangular(chol, full.flatten(1), upper=False)
    v, u = torch.linalg.eigh(white @ white.T)
    r = 96
    u = u.flip(1)[:, :r]
    print("coverage", float(v[-r:].sum() / total), float(v.sum() / total))
    a = torch.linalg.solve_triangular(chol.T, u, upper=True)
    b = (u.T @ white).T.reshape(36, 16, 128, r)
    step = b.abs().amax(2, True).clamp_min(1e-8) / 127
    axis = (b / step).round().clamp(-127, 127).to(torch.int8)
    torch.save(
        {
            "ctx_mu": mu.cpu(),
            "ctx_input": a.cpu().half(),
            "ctx_axis": axis.cpu(),
            "ctx_step": step.cpu(),
        },
        dest / "regression.pt",
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        collect()
    else:
        fit(sys.argv[1])
