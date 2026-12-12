"""Corrections on sparse rows selected by teacher-query attention in reconstructed space."""

import torch
from wire176 import encode_delta


def continuation_fit(layers, obs, count, ridge, emphasis):
    basis = []
    target = []
    ids = []
    for (k, v, _), (q, right, end, y) in zip(layers, obs):
        n = k.size(2) - 1
        logits = (q @ k[0, :, :n].transpose(1, 2)).float() / 128**0.5
        a = torch.cat([logits, right], -1).softmax(-1)
        err = y.float() - (a.bfloat16() @ torch.cat([v[0, :, :n], end], 1)).float()
        a = a[:, :, :n]
        # Cover the maxima across all teacher time steps, including the first.
        t = torch.arange(a.size(1), device=a.device) // 4
        w = (1 + t.float()).pow(-emphasis)
        priority = (a.square() * w[:, None]).sum(1)
        idx = priority.topk(count, dim=1).indices
        basis.append(a.gather(-1, idx[:, None].expand(-1, a.size(1), -1)))
        ids.append(idx)
        target.append(err)
    design = torch.stack(basis)
    residual = torch.stack(target)
    wt = design.transpose(-1, -2) * w
    reg = ridge * torch.eye(count, device=design.device)
    sol = torch.linalg.solve_ex(wt @ design + reg, wt @ residual)[0]
    return encode_delta(torch.stack(ids), sol)
