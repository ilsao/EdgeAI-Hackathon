"""Select support for V updates by regularized orthogonal matching pursuit."""

import torch


def design(layers, obs, count, early):
    bases = []
    errs = []
    rows = []
    for (k, v, _), (q, right, end, y) in zip(layers, obs):
        n = k.size(2) - 1
        a = (q @ k[0, :, :n].transpose(1, 2)).float() / 128**0.5
        p = torch.cat([a, right], -1).softmax(-1)
        err = y.float() - (p.bfloat16() @ torch.cat([v[0, :, :n], end], 1)).float()
        t = torch.arange(q.size(1), device="cuda") // 4
        w = (1 + t.float()).pow(-0.5 * early)
        a = p[:, :, :n] * w[:, None]
        energy = a.square().sum(1)
        idx = energy.topk(max(count * 4, 64), dim=1).indices
        bases.append(a.gather(-1, idx[:, None].expand(-1, a.size(1), -1)))
        errs.append(err * w[:, None])
        rows.append(idx)
    return torch.cat(bases), torch.cat(errs), torch.stack(rows)


def matching(basis, err, steps, ridge):
    gram = basis.transpose(1, 2) @ basis
    gram += torch.eye(gram.size(-1), device=gram.device) * ridge
    rhs = basis.transpose(1, 2) @ err
    seq = torch.arange(len(basis), device=gram.device)
    skip = torch.zeros_like(gram[:, :, 0], dtype=torch.bool)
    chosen = []
    for _ in range(steps):
        diag = gram.diagonal(dim1=-2, dim2=-1).clamp_min(ridge)
        merit = rhs.square().sum(2) / diag
        idx = merit.masked_fill_(skip, -1.0).argmax(-1)
        chosen.append(idx)
        skip[seq, idx] = True
        g = gram[seq, idx][:, None]
        scale = g.transpose(1, 2) / diag[seq, idx, None, None]
        rhs -= scale * rhs[seq, idx][:, None]
        gram -= scale * g
    return torch.stack(chosen, 1)


def pursue(state, count, ridge, encode_delta):
    basis, err, rows = state
    chosen = matching(basis, err, count, ridge)
    idx = rows.gather(2, chosen.view(36, 8, count))
    a = basis.gather(-1, chosen[:, None].expand(-1, basis.size(1), -1))
    at = a.transpose(1, 2)
    reg = ridge * torch.eye(count, device="cuda")
    sol = torch.linalg.solve_ex(at @ a + reg, at @ err)[0].reshape(36, 8, count, 128)
    return encode_delta(idx, sol)
