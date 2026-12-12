"""Match withheld-query proxy responses with sparse V corrections."""

import torch
from wire176 import encode_delta


def broad_basis(layers, kv, groups, count):
    basis = []
    residual = []
    ids = []
    raw = []
    for (k, v, _), (key, value), (q, z) in zip(layers, kv, groups):

        def attend(t, x, q=q, z=z):
            logits = (q @ t[0].transpose(1, 2)).float() / 128**0.5
            den = logits.logsumexp(-1)
            prob = (logits - den[:, :, None]).exp()
            mass = (den - z).sigmoid()
            mean = (prob.bfloat16() @ x[0]).float()
            return prob, mass, mean

        _, a, teacher = attend(key, value)
        prob, b, approx = attend(k, v)
        weight = (a * b).sqrt()[:, :, None]
        err = (teacher - approx) * weight
        score = prob * weight
        positions = score.square().sum(1).topk(count, dim=1).indices
        ids.append(positions)
        mat = score.gather(-1, positions[:, None].expand(-1, score.size(1), -1))
        basis.append(mat)
        residual.append(err)
        h = torch.arange(8, device=q.device)[:, None]
        raw.append(value[0, h, positions].float() - v[0, h, positions].float())
    return torch.stack(ids), torch.stack(basis), torch.stack(residual), torch.stack(raw)


def fit_broad(state, ridge, scale, prior=0.0):
    ids, design, residual, raw = state
    wt = design.transpose(-1, -2)
    reg = ridge * torch.eye(ids.size(-1), device=design.device)
    sol = torch.linalg.solve_ex(wt @ design + reg, wt @ residual + ridge * prior * raw)[
        0
    ]
    return encode_delta(ids, sol * scale)
