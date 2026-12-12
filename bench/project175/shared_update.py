"""Encoder-side optimization, using reconstruction errors with the residual codes fixed."""

import torch


def normalized(obj, side):
    code, step = side
    code = code.cuda()
    z = torch.stack([code % 16, code // 16], -1).view(*step.shape, 64)
    return ((z.float() - 7) * step.cuda()[:, :, None]).flatten(1)


def lloyd(z):
    # Retain the canonical INT4 decoder. Find a least-squares scale for each
    # group with range -7...8; initialize several scale alternatives.
    z = z.reshape(len(z), -1, 1, 64)
    step = z.abs().amax(-1, True).clamp_min(1e-7) / 7
    step = step * z.new_tensor([0.70, 0.82, 0.91, 1.0, 1.07]).view(1, 1, -1, 1)
    for _ in range(4):
        c = (z / step).round().clamp(-7, 8)
        step = (
            (z * c).sum(-1, True) / c.square().sum(-1, True).clamp_min(1.0)
        ).clamp_min(1e-7)
    step = step.half()
    c = (z / step).round().clamp(-7, 8)
    losses = (c * step - z).square().sum(-1)
    take = losses.argmin(-1, keepdim=True)
    scales = step.squeeze(-1).gather(-1, take)
    codes = (((z.squeeze(2) / scales).round().clamp(-7, 8) + 7).byte()).flatten(1)
    return (codes[:, ::2] + 16 * codes[:, 1::2]).cpu(), scales.squeeze(-1).cpu()


def deproject(x, pos):
    freq = pos.float()[:, None] * 1000000 ** (
        -torch.arange(0, 128, 2, device=x.device) / 128
    )
    co, si = freq.cos(), freq.sin()
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * co + b * si, b * co - a * si), -1)


def directions(obj, kv, restored, scores, peaks, configs):
    n = kv[0][0].size(2)
    pos = torch.arange(n, device="cuda")
    # Diagonal normal equations for each token, in units of normalized PCA features.
    num = torch.zeros(len(configs), n, obj.dim, device="cuda")
    denom = torch.zeros_like(num)
    for i, ((k, v), (kh, vh, _)) in enumerate(zip(kv, restored)):
        raw = torch.cat(
            [deproject(k[0].float() - kh[0].float(), pos), v[0].float() - vh[0].float()]
        )
        err = (raw @ obj.params["basis"][i].float()) / obj.params["rms"][i, :, None]
        mag = err.square().mean(-1).sqrt().clamp_min(1.0e-4)
        err = err * (3.0 / mag).clamp_max(1.0)[:, :, None]
        x = scores[i].clamp_min(1.0e-10)
        y = peaks[i].clamp_min(1.0e-10)
        x = (x / x[:, 4:-4].mean(-1, True)).clamp(0.01, 100)
        y = (y / y[:, 4:-4].mean(-1, True)).clamp(0.01, 100)
        m = obj.params["map"][i]
        diag = m.float().square().view(16, 128, -1).sum(1)
        for j, (sx, sy, vw) in enumerate(configs):
            w = x.pow(sx) * y.pow(sy)
            w = torch.cat([w, vw * w])
            a = (err * w[:, :, None]).transpose(0, 1).reshape(n, -1)
            num[j] += (a.bfloat16() @ m).float()
            denom[j] += w.T.contiguous() @ diag
    dz = num / denom.clamp_min(0.03) / obj.params["sigma"]
    dz[:, :4] = 0
    dz[:, -4:] = 0
    return dz.clamp(-2, 2)


def replace(core, side):
    ((fields, _), extra), offsets = core
    return ((fields, side), extra), offsets


def attention_deltas(obj, kv, restored, group):
    n = kv[0][0].size(2)
    delta = torch.zeros(3, n, obj.dim, device="cuda")
    scale = torch.zeros_like(delta)
    pos = torch.arange(n, device="cuda")
    for i, ((key, value), (kh, vh, _), (q, z)) in enumerate(zip(kv, restored, group)):
        # Project corrections along query directions with actual attention support.
        def probs(k, q=q, z=z):
            x = (q @ k[0].transpose(1, 2)).float() / 128**0.5
            den = x.logsumexp(-1)
            return (x - den[:, :, None]).exp(), (den - z).sigmoid()

        p, a = probs(key)
        ph, b = probs(kh)
        diff = (p.bfloat16() @ value[0]).float() - (ph.bfloat16() @ vh[0]).float()
        # Approximate diagonal Gauss-Newton step for attention-weighted V.
        mass = (a * b).sqrt()
        weights = mass[:, :, None] * ph
        dv = (weights.transpose(1, 2).bfloat16() @ diff.bfloat16()).float()
        cov = weights.sum(1)
        denom = cov + 0.02
        dv = dv / denom[:, :, None]
        # Softmax divergence gradient for content vs suffix.
        diff = p * a[:, :, None] - ph * b[:, :, None]
        dk = (diff.transpose(1, 2).bfloat16() @ q).float() / 128**0.5
        norm = q.float().square().sum(-1, True) / 128
        curv = ((p * a[:, :, None] + ph * b[:, :, None]) * 0.5 * norm).sum(1)
        dk = dk / (curv + 0.06)[:, :, None]
        delta0 = torch.cat([deproject(dk, pos), dv])
        raw = torch.cat(
            [
                deproject(key[0].float() - kh[0].float(), pos),
                value[0].float() - vh[0].float(),
            ]
        )
        unit = obj.params["rms"][i, :, None]
        basis = obj.params["basis"][i].float()
        x = (delta0 @ basis) / unit
        r = (raw @ basis) / unit
        w = (cov / cov[:, 4:-4].mean(-1, True).clamp_min(1e-8)).clamp(0.01, 100).sqrt()
        w = torch.cat([w, w])
        m = obj.params["map"][i]
        diag = m.float().square().view(16, 128, -1).sum(1)
        for j, d in enumerate([r, x, x]):
            ww = w if j != 2 else w.square().clamp(0.02, 24)
            d = d * (2 / d.square().mean(-1, True).sqrt().clamp_min(1e-6)).clamp_max(1)
            update = (d * ww[:, :, None]).transpose(0, 1).reshape(n, -1)
            delta[j] += (update.bfloat16() @ m).float()
            scale[j] += ww.T.contiguous() @ diag
    delta = delta / scale.clamp_min(0.05) / obj.params["sigma"]
    delta[:, :4] = delta[:, -4:] = 0
    return delta.clamp(-2, 2)


def exact(obj, kv):
    n = kv[0][0].size(2)
    pos = torch.arange(n, device="cuda")
    reduced = torch.zeros(n, obj.dim, device="cuda")
    for i, (k, v) in enumerate(kv):
        x = (
            torch.cat((deproject(k[0], pos), v[0].float()))
            - obj.params["mean"][i, :, None]
        )
        y = (x @ obj.params["basis"][i].float()) / obj.params["rms"][i, :, None]
        z = y.transpose(0, 1).reshape(n, -1)
        reduced += (z.bfloat16() @ obj.params["map"][i]).float()
    proj = (reduced / obj.params["sigma"]).view(n, -1, 64)
    return proj.flatten(1)
