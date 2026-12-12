"""Estimate per-head response differences using multiple input-agnostic prompts."""

import torch


def match(layers, obs):
    output = []
    for (k, v, _), (q, z, denom, moment, _, _) in zip(layers, obs):
        logits = (q @ k[0].transpose(1, 2)).float() / 128**0.5
        inner = logits[:, :, 4:-4].logsumexp(-1)
        sink = torch.cat((logits[:, :, :4], logits[:, :, -4:]), -1).logsumexp(-1)
        total = logits.logsumexp(-1)
        # Match log-partition under a single shared bias vector on reconstructed content.
        # Keep the high precision boundary fixed.
        target = (
            denom - (1 - (sink - denom).exp()).clamp_min(0.001).log().neg() - inner
        ).clamp(-2.0, 2.0)
        weight = ((inner - sink).sigmoid() * (denom - z).sigmoid()).sqrt()[:, :, None]
        x = q.float() * weight / 128**0.5
        xt = x.transpose(1, 2)
        mat = xt @ x
        rhs = xt @ (target[:, :, None] * weight)
        sol = torch.linalg.solve_ex(mat + torch.eye(128, device=x.device) * 0.6, rhs)[
            0
        ].squeeze(-1)
        adjust = (q.float() @ sol[:, :, None]) / 128**0.5
        logits[:, :, 4:-4] += adjust
        total = logits.logsumexp(-1)
        prob = (logits - total[:, :, None]).exp()
        delta = moment.float() - (prob.bfloat16() @ v[0]).float()
        w = ((total - z).sigmoid() * (denom - z).sigmoid()).sqrt()[:, :, None]
        edge = prob[:, :, :4]
        rest = 1 - edge.sum(-1, True) - prob[:, :, -4:].sum(-1, True)
        a = torch.cat([edge, rest], -1) * w
        mat = a.transpose(1, 2)
        reg = torch.eye(5, device=q.device) * (0.002 * q.size(1))
        dv = torch.linalg.solve_ex(mat @ a + reg, mat @ (delta * w))[0]
        output.append((sol, dv))
    return output


def adjust(layers, adj, factor, vscale):
    out = []
    for (k, v, m), (bias, delta) in zip(layers, adj):
        kn = k.clone()
        vn = v.clone()
        kn[0, :, 4:-4] = (k[0, :, 4:-4].float() + factor * bias[:, None]).bfloat16()
        vn[0, :, :4] = (v[0, :, :4].float() + vscale * delta[:, :4]).bfloat16()
        vn[0, :, 4:-4] = (v[0, :, 4:-4].float() + vscale * delta[:, 4:5]).bfloat16()
        out.append((kn, vn, m))
    return out
