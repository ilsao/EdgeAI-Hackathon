"""Fit same-head K-PQ -> V corrections from existing activation samples.

Dispatched by the resident pool through train.py with kvpred_fit=true.
Use 16 shards for collection, then one task with source=<collection tag>.
No Qwen weights, benchmark prompts or labels are read here.
"""

import hashlib
import json
import os
from pathlib import Path
import re

import torch

from build import HERE, SOURCE


WORK = Path(os.environ["KV_WORK"])
RESULTS = WORK / "astra-v1/results"
SOURCES = ("1016884", "1017008")
TRAIN_PARTS = 12


def frozen():
    file = SOURCE / "assets.pt"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if digest != json.loads((HERE.parent / "v13/v13_exact.json").read_bytes())["assets.pt"]:
        raise ValueError("unrecognized calibration assets")
    return torch.load(file, map_location="cpu", weights_only=True)


def quantized(p, layer, j, raw, return_idx=False):
    """Match v13's decoder, including its two-stage gain rounding."""
    sl = slice(j * 8, (j + 1) * 8)
    rotate = p["rotate"][layer, sl].float()
    scale = p["scale"][layer, sl].float()[:, None]
    book = p["values" if j else "keys"][layer].float()
    _, groups, _, width = book.shape
    z = (raw @ rotate) / scale
    z = z[..., :groups * width].reshape(8, -1, width, groups).permute(0, 3, 1, 2)
    scores = z @ book.transpose(-1, -2)
    scores.mul_(2).sub_(book.square().sum(-1).unsqueeze(2))
    idx = scores.argmax(-1)
    centers = book.gather(2, idx[..., None].expand(-1, -1, -1, width))
    y = centers.permute(0, 2, 3, 1).flatten(2)
    y = torch.nn.functional.pad(y, (0, 128 - groups * width)) * scale
    y = y @ rotate.transpose(1, 2)
    gain = raw.norm(dim=2) / y.norm(dim=2).clamp_min(1e-6)
    gain = (96 * gain).round().clamp(1, 255)
    sym = (10 * (gain / 88).log2()).round().clamp(0, 15)
    decoded = y * ((88 * torch.exp2(0.1 * sym)).round() / 96)[..., None]
    return (decoded, idx) if return_idx else decoded


def moments(x, y, truth, vq):
    # Augment the last column with a constant to fit a per-head intercept.
    x = torch.nn.functional.pad(x, (0, 1), value=1.)
    truth = torch.nn.functional.pad(truth, (0, 1), value=1.)
    return {
        "xx": x.transpose(1, 2) @ x,
        "xy": x.transpose(1, 2) @ y,
        "shift": x.roll(1, 1).transpose(1, 2) @ y,
        "oracle_xx": truth.transpose(1, 2) @ truth,
        "oracle_xy": truth.transpose(1, 2) @ y,
        "yy": y.square().sum((1, 2)),
        "pq": (y - vq).square().sum((1, 2)),
    }


def residuals(p, part):
    axis = (p["axis"] * p["step"]).view(36, -1, 256).bfloat16()
    # Both archives store 5 documents per shard, with 256 positions sampled
    # per document. Group the same shard IDs together across both sources.
    rows = []
    for name in SOURCES:
        source = WORK / "transfer" / name / f"{part}.pt"
        x, _ = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
        assert x.shape == (36, 16, 1280, 128)
        rows.append(x.cuda())
    n = sum(x.size(2) for x in rows)
    reduced = torch.zeros(n, 256, device="cuda")
    raw = []
    for layer in range(36):
        x = torch.cat([a[layer] for a in rows], 1).float()
        y = (x - p["mean"][layer, :, None].float()) @ p["basis"][layer].float()
        z = (y / p["rms"][layer, :, None]).transpose(0, 1).reshape(n, -1)
        reduced += (z.bfloat16() @ axis[layer]).float()
        raw.append(y)
    proj = (reduced / p["sigma"]).view(n, -1, 64)
    step = (proj.abs().amax(-1, True).clamp_min(1e-7) / 7).half()
    code = (proj / step).round().clamp(-7, 7)
    latent = ((code * step).flatten(1) * p["sigma"]).bfloat16()
    for i, y in enumerate(raw):
        approx = (latent @ axis[i].T).view(n, 16, 128).transpose(0, 1)
        predicted = approx.float() * p["rms"][i, :, None]
        yield (y - predicted).chunk(2, 0)


def collect(part, out):
    p = {k: v.cuda() for k, v in frozen().items()}
    stats = []
    for i, (k, v) in enumerate(residuals(p, part)):
        stats.append(moments(quantized(p, i, 0, k), v, k, quantized(p, i, 1, v)))
    result = {name: torch.cat([s[name] for s in stats]).cpu() for name in stats[0]}
    assert all(torch.isfinite(x).all() for x in result.values())
    torch.save(result, out / f"moment{part}.pt")
    print("kvpred collected", part, k.size(1), "positions", flush=True)


def total(folder, parts):
    result = {}
    for part in parts:
        cache = torch.load(folder / f"moment{part}.pt", map_location="cpu", weights_only=True)
        for k, value in cache.items():
            if k in result:
                result[k].add_(value.cuda())
            else:
                result[k] = value.cuda()
    return result


def reduced_rank(xx, xy, rank, ridge):
    # Minimize ||Y-XAB-b||^2 + lambda ||AB||^2. Whiten X by its
    # regularized Cholesky factor, then truncate the cross moment by SVD.
    n = xx[:, -1:, -1:]
    mx = xx[:, -1:, :-1] / n
    my = xy[:, -1:, :] / n
    a = xx[:, :-1, :-1] / n - mx.transpose(1, 2) @ mx
    b = xy[:, :-1] / n - mx.transpose(1, 2) @ my
    s = a.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-7)
    a += (ridge * s[:, None, None]) * torch.eye(128, device=a.device)
    chol = torch.linalg.cholesky(a)
    c = torch.linalg.solve_triangular(chol, b, upper=False)
    u = torch.linalg.eigh(c @ c.transpose(1, 2)).eigenvectors.flip(-1)[:, :, :rank]
    left = torch.linalg.solve_triangular(chol.transpose(1, 2), u, upper=True)
    right = u.transpose(1, 2) @ c
    bias = my - (mx @ left) @ right
    return left, right, bias


def explained(data, weight, key="xx", cross="xy"):
    err = ((data[key] @ weight - 2 * data[cross]) * weight).sum((1, 2))
    return -err / data["yy"].clamp_min(1e-12)


def describe(x):
    assert torch.isfinite(x).all()
    return dict(mean=x.mean().item(), median=x.median().item(),
                positive=(x > 0).sum().item(), heads=x.view(36, 8).tolist())


def combine(folder, out, rank, ridge):
    assert 1 <= rank <= 24 and ridge > 0
    train = total(folder, range(TRAIN_PARTS))
    check = total(folder, range(TRAIN_PARTS, 16))
    left, right, bias = reduced_rank(train["xx"], train["xy"], rank, ridge)
    # Validate the actual FP16 factors loaded on the other side.
    left, right, bias = left.half(), right.half(), bias.half()
    expected = torch.cat([left.float() @ right.float(), bias.float()], 1)
    a, b, c = reduced_rank(train["oracle_xx"], train["oracle_xy"], rank, ridge)
    oracle = torch.cat([a @ b, c], 1)
    report = dict(
        source=folder.name, rank=rank, ridge=ridge, archives=SOURCES,
        fit_positions=int(train["xx"][0, -1, -1]), held_positions=int(check["xx"][0, -1, -1]),
        fit=describe(explained(train, expected)), held=describe(explained(check, expected)),
        shifted=describe(explained(check, expected, cross="shift")),
        oracle=describe(explained(check, oracle, "oracle_xx", "oracle_xy")),
        v6=describe(1 - check["pq"] / check["yy"].clamp_min(1e-12)),
    )
    for k in ("fit", "held", "shifted", "oracle", "v6"):
        print(k, {a: b for a, b in report[k].items() if a != "heads"}, flush=True)
    (out / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    assets = frozen()
    assets.update(
        kv_left=left.view(36, 8, 128, rank).contiguous().cpu(),
        kv_right=right.view(36, 8, rank, 128).contiguous().cpu(),
        kv_bias=bias.view(36, 8, 1, 128).contiguous().cpu(),
    )
    target = out / "assets.pt"
    torch.save(assets, target)
    assert target.stat().st_size <= 100 * 2**20
    from kvpred_build import build
    build(target)


def int8_group(x):
    """One learned FP16 scale per 32 entries of a feature across centroids."""
    size = 32 if x.size(-2) % 32 == 0 else x.size(-2)
    y = x.unflatten(-2, (-1, size)).float()
    s = (y.abs().amax(-2, True) / 127).clamp_min(2**-23).half()
    for _ in range(2):
        q = (y / s).round().clamp_(-127, 127)
        s = ((q * y).sum(-2, True) / q.square().sum(-2, True).clamp_min(1)).clamp_min(2**-23).half()
    q = (y / s).round().clamp_(-127, 127).to(torch.int8)
    rec = (q.float() * s.float()).half().view_as(x)
    return q.view_as(x), s, rec


def relative(x, y):
    """Relative RMS perturbation, computed over all elements."""
    return ((y.float() - x.float()).norm() / x.float().norm().clamp_min(1.e-12)).item()


def compact_assets(folder, out):
    # Preserve the matrix inverted by __init__ and the rotation used for
    # assignment. Report both perturbations separately as sensitivity probes.
    file = folder / "assets.pt"
    original = torch.load(file, weights_only=True, map_location="cpu")
    p = {name: x.cuda() for name, x in original.items()}
    save = original.copy()
    estimate = p.copy()
    report = dict(source=folder.name, original_bytes=file.stat().st_size, tensors={})
    for name in ("keys", "values", "kv_left", "kv_right", "rotate", "basis"):
        x = p[name]
        q, scale, decoded = int8_group(x)
        include = name not in ("basis", "rotate")
        detail = dict(rel_rms=relative(x, decoded), included=include,
                      saving=x.nbytes - q.nbytes - scale.nbytes)
        if name == "basis":
            exact = torch.linalg.inv(x.float())
            approx, info = torch.linalg.inv_ex(decoded.float())
            valid = (info == 0) & approx.isfinite().all((-1, -2))
            detail["singular"] = int((~valid).sum())
            if valid.any():
                detail["relative_inverse"] = relative(exact[valid], approx[valid])
        if name == "rotate":
            detail["gram_drift"] = relative(
                x.float().transpose(-1, -2) @ x.float(),
                decoded.float().transpose(-1, -2) @ decoded.float())
        if include:
            save[name] = q.cpu()
            save["int8_scale_" + name] = scale.cpu()
            estimate[name] = decoded
        report["tensors"][name] = detail
    # Synthetic prompts only. Compare assigned centroids and reconstruction
    # error on a withheld regression shard under both precisions.
    acc = {"keys": [], "values": [], "predicted_v": []}
    for i, (k, v) in enumerate(residuals(p, 15)):
        def predict(params, y):
            a = params["kv_left"][i].float()
            b = params["kv_right"][i].float()
            return y @ a @ b + params["kv_bias"][i].float()
        for j, (name, residual) in enumerate((("keys", k), ("values", v))):
            a, idx = quantized(p, i, j, residual, return_idx=True)
            b, other = quantized(estimate, i, j, residual, return_idx=True)
            changed = (idx != other).float().mean()
            acc[name].append(torch.stack([(a - residual).square().sum(),
                                          (b - residual).square().sum(), changed]))
            if not j:
                acc["predicted_v"].append(torch.stack([(predict(p, a) - v).square().sum(),
                                                       (predict(estimate, b) - v).square().sum()]))
    report["positions"] = v.shape[1]
    for name, rows in acc.items():
        values = torch.stack(rows).mean(0)
        report[name] = dict(sse_ratio=(values[1] / values[0]).item())
        if len(values) == 3:
            report[name]["symbol_change"] = values[2].item()
    target = out / "assets.pt"
    torch.save(save, target)
    report["compact_bytes"] = target.stat().st_size
    (out / "calibration.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report, flush=True)
    from kvpred_build import build_int8
    build_int8(target)


@torch.inference_mode()
def main(task):
    out = RESULTS / task["tag"]
    if task["parts"] == 16 and "source" not in task:
        collect(task["part"], out)
    elif task["parts"] == 1 and re.fullmatch("[a-z0-9_]+", task["source"]) and task.get("asset_int8"):
        compact_assets(RESULTS / task["source"], out)
    elif task["parts"] == 1 and re.fullmatch("[a-z0-9_]+", task["source"]):
        combine(RESULTS / task["source"], out, task.get("rank_dim", 16), task.get("ridge", 0.06))
    else:
        raise ValueError("expected 16 collection tasks or one merge task with source")
