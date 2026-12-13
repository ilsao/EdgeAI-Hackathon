"""Marginal missing-residual sensitivity. Uses only training-article teacher scores."""

import json
import sys
from pathlib import Path

import torch
from fd import f
from shared185 import OLD
from training import examples
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent
BINS = 193
HALF = 96
SCALE = 16


def folder(job):
    d = f.WORK / "tangent199" / str(job)
    d.mkdir(parents=True, exist_ok=True)
    return d


def scores(obj, peaks, residual):
    g = obj.finalize.__globals__
    n = peaks.shape[-1]
    rank = obj.select(peaks, 0.5)
    pos = torch.arange(n, device="cuda")
    for i, (k, v) in enumerate(residual):
        r = (
            torch.cat((g["rotary"](k[0], pos, True), v[0].float()))
            - obj.params["mean"][i, :, None].float()
        )
        err = (r @ obj.params["basis"][i].float()).norm(dim=-1)
        z = err / err[:, 4:-4].mean(-1, True).clamp_min(1e-6)
        rank[i] *= z.reshape(2, 8, n).mean(0).clamp(0.25, 4.0).pow(0.35)
    x = rank[:, :, 4:-4].clamp_min(1e-15).log()
    cut = x.flatten().topk(round(n * 37), sorted=True).values[-1]
    return (x - cut).view(288, -1)


@torch.inference_mode(False)
def influence(model, kv, errors, suffix):
    # Differentiate one teacher logit contrast. Only calibration uses real suffixes.
    tokens = torch.tensor([suffix], device="cuda")
    vals = [x.detach().clone().requires_grad_() for p in kv for x in p]
    cache = DynamicCache.from_legacy_cache(list(zip(vals[::2], vals[1::2])))
    with torch.enable_grad():
        y = (
            model(
                input_ids=tokens,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            .logits[0, -1]
            .float()
        )
        top = y.topk(4).values
        gap = top[0] - torch.logsumexp(top[1:], 0)
        grad = torch.autograd.grad(gap, vals)
    del y, vals, cache
    with torch.no_grad():
        parts = []
        for j, (dk, dv) in enumerate(errors):
            u = (grad[2 * j][0, :, 4:-4].float() * dk.float()).sum(-1)
            v = (grad[2 * j + 1][0, :, 4:-4].float() * dv.float()).sum(-1)
            parts.append(u.square() + v.square() + 0.5 * u * v)
        mag = torch.cat(parts)
        return mag / mag.sum().clamp_min(1e-20)


@torch.inference_mode()
def train(start, count):
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = f.codec(OLD.parent / "refine198/compress.py", 1, model, tok)
    g = obj.finalize.__globals__
    result = []
    for it, (prefix, suffixes) in enumerate(
        examples(tok, f.shard, start + count, seed=772361)
    ):
        if it < start:
            continue
        t = f.seconds()
        ids = torch.tensor([prefix], device="cuda")
        _, kv, q = f.prefill(model, ids, 32)
        peak, side, res = obj.prepare(kv, q, {"input_ids": ids})
        score = scores(obj, peak, res)
        pos = torch.arange(ids.numel(), device="cuda")
        errors = []
        for j, (k, v) in enumerate(res):
            mu = obj.params["mean"][j, :, None].float()
            a = (k[0].float() - g["rotary"](mu[:8], pos))[:, 4:-4]
            b = (v[0].float() - mu[8:])[:, 4:-4]
            errors.append((a.bfloat16(), b.bfloat16()))
        del side, res, peak
        bins = (score * SCALE).round().long().add_(HALF).clamp_(0, BINS - 1)

        def histogram(x, bins=bins):
            return x.new_zeros(288, BINS, dtype=torch.float64).scatter_add_(
                1, bins, x.double()
            )

        data = [histogram(torch.ones_like(score))]
        for suf in suffixes:
            m = influence(model, kv, errors, suf)
            data.extend([histogram(m), histogram(m.sqrt())])
        row = torch.stack(data)
        assert torch.isfinite(row).all() and torch.allclose(
            row[1::2].sum((1, 2)), row.new_ones(5)
        )
        result.append(row.cpu())
        print(
            it,
            len(prefix),
            round(float(row[1::2, :, HALF:].sum() / 5), 5),
            round(f.seconds() - t, 2),
            flush=True,
        )
        del errors, kv, q
    assert (
        len(result) == count
        and not f.hooks(model)
        and all(p.grad is None for p in model.parameters())
    )
    torch.save(torch.stack(result), folder(f.job) / f"marginal{f.shard}.pt")


def shifts(data):
    # Estimate the expected marginal cost at the old selection threshold.
    centers = (torch.arange(BINS, device=data.device) - HALF).double() / SCALE
    window = torch.exp(-0.5 * (centers / 0.45).square())
    out = {}
    for k, mag in [("rms", data[:, 1::2]), ("abs", data[:, 2::2])]:
        mass = mag.mean(1)
        norm = mass.sum((1, 2), True)
        avg = mass / norm
        v = avg @ window
        count = data[:, 0] @ window
        # Partial pooling for heads with few observations near the boundary.
        prior = v.sum() / count.sum()
        add = count.mean(1, True)
        h = (v + 0.35 * add * prior).sum(0) / (count + 0.35 * add).sum(0)
        alpha = (h / prior).log()
        out[k] = (alpha * (0.25 if k == "rms" else 0.5)).clamp(-0.8, 0.8).float()
    return out


def estimate(data, delta):
    # Soft counts approximate the original top-k using only binned scores.
    dev = data.device
    x = (torch.arange(BINS, device=dev) - HALF).double() / SCALE
    target = data[:, 0, :, HALF:].sum((1, 2))
    x = x[None, None, :] + delta[None, :, None]
    lo = torch.full_like(target, -2.0)
    hi = -lo
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        keep = ((x - mid[:, None, None]) * SCALE + 0.5).clamp(0.0, 1.0)
        high = (data[:, 0] * keep).sum((1, 2)) > target
        lo = torch.where(high, mid, lo)
        hi = torch.where(high, hi, mid)
    return ((1 - keep[:, None]) * data[:, 1:]).sum((2, 3)) / data[:, 1:].sum((2, 3))


def fit(job):
    d = folder(job)
    rows = [torch.load(d / f"marginal{i}.pt", weights_only=True) for i in range(16)]
    a = torch.cat(rows[:12]).cuda()
    b = torch.cat(rows[12:]).cuda()
    maps = shifts(a)
    report = {"job": job, "fit": len(a), "test": len(b), "scores": {}}
    base = estimate(b, maps["rms"] * 0)
    for key, dx in maps.items():
        loss = estimate(b, dx)
        rec = {"std": dx.std().item(), "min": dx.min().item(), "max": dx.max().item()}
        for k, slice_ in [("energy", slice(0, 10, 2)), ("absolute", slice(1, 10, 2))]:
            ratio = loss[:, slice_].mean(0) / base[:, slice_].mean(0)
            rec[k] = {
                "ratio": ratio.tolist(),
                "mean": ratio.mean().item(),
                "win": int((loss[:, slice_].mean(1) < base[:, slice_].mean(1)).sum()),
            }
        report["scores"][key] = rec
    print(report)
    torch.save({k: v.cpu().view(36, 8) for k, v in maps.items()}, d / "offsets.pt")
    (HERE / "results/marginal.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(int(sys.argv[2]), int(sys.argv[3]))
    else:
        fit(sys.argv[2])
