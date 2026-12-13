"""Apply quantization error feedback in the attention basis on the direct branch."""

import sys

import torch
from ans185 import wire185
from direct185 import cap
from panel176 import size
from pilot185 import trial
from plus185 import choose_direct, estimate_teacher
from pursuit185 import matching
from shared185 import f, folder


def feedback(state, count, ridge):
    basis, err, rows = state
    chosen = matching(basis, err, count, ridge)
    idx = rows.gather(2, chosen.view(36, 8, count))
    a = basis.gather(-1, chosen[:, None].expand(-1, basis.size(1), -1))
    at = a.transpose(1, 2)
    gram = at @ a + ridge * torch.eye(count, device="cuda")
    sol = torch.linalg.solve_ex(gram, at @ err)[0]
    # Triangular elimination in descending order of matching-pursuit importance.
    # Move each INT4 quantization error into the as-yet unquantized values.
    rev = torch.linalg.cholesky_ex(gram.flip((1, 2)))[0].flip((1, 2))
    basis = rev.transpose(1, 2)
    code = []
    scales = []
    work = sol.clone()
    for j in range(count):
        y = work[:, j].view(-1, 4, 1, 32)
        s = y.abs().amax(-1, True).clamp_min(1e-5) / 7
        s = s * y.new_tensor([0.8, 0.91, 1.0, 1.08])[None, None, :, None]
        for _ in range(2):
            c = (y / s).round().clamp(-7, 8)
            s = (
                (c * y).sum(-1, True) / c.square().sum(-1, True).clamp_min(1)
            ).clamp_min(1e-7)
        s = s.half()
        c = (y / s).round().clamp(-7, 8)
        ix = (y - c * s).square().sum(-1).argmin(-1, True)
        step = s.gather(2, ix.unsqueeze(-1)).squeeze(2)
        z = c.gather(2, ix.unsqueeze(-1).expand(-1, -1, -1, 32)).squeeze(2)
        code.append((z + 7).byte())
        scales.append(step)
        resid = (y.squeeze(2) - z * step).flatten(1)
        if j + 1 < count:
            rhs = basis[:, j + 1 :, j, None] * resid[:, None]
            work[:, j + 1 :] += torch.linalg.solve_triangular(
                basis[:, j + 1 :, j + 1 :], rhs, upper=False
            )
    d = torch.stack(code, 1).view(36, 8, count, 4, 32)
    s = torch.stack(scales, 1).view(36, 8, count, 4, 1)
    return idx.short().cpu(), (d[..., ::2] + 16 * d[..., 1::2]).cpu(), s.cpu()


def setup(obj):
    return f.codec(folder("1024451") / "pilot/compress.py", 1, obj.model, obj.tok)


def variants(obj, kit, kv, q, ids, rec, row):
    glob = kit.finalize.__globals__
    ops = [
        glob[x]
        for x in ("local_logits", "encode_delta", "add_delta", "continuation_fit")
    ]
    n = ids.numel()
    _, obs, full, tokens = glob["measure"](kit, kv, ids, True)
    teacher = estimate_teacher(obj.model, kv, tokens, ops[0])
    kit.importance = lambda *_: row["scores"].cuda()
    state = kit.prepare(kv, q, {"input_ids": ids})
    core = kit.allocate(
        kv, *state, row["peaks"].cuda(), row["budget"], row["weight"], False
    )
    del state
    data = kit.finalize(kv, core, obs, row["weight"])
    wire = wire185(kit, data)
    count = cap(n, wire)
    assert count >= 1
    restored = kit.recover(data)
    for key, fn in [
        ("omp", glob["pursue"]),
        ("feedback", lambda state, n, r, encode: feedback(state, n, r)),
    ]:
        t = f.seconds()
        saved = choose_direct.__globals__["pursue"]
        try:
            choose_direct.__globals__["pursue"] = fn
            block, cost = choose_direct(
                obj.model, restored, full, obs, tokens, teacher, count, ops
            )
        finally:
            choose_direct.__globals__["pursue"] = saved
        result = ops[2]([(k, v.clone(), m) for k, v, m in restored], block)
        yield (
            key,
            result,
            size((wire, block, True)),
            {"count": count, "loss": cost, "time": f.seconds() - t},
        )
        del result


if __name__ == "__main__":
    trial(sys.argv[1], sys.argv[2], int(sys.argv[3]), "direct", variants, setup)
