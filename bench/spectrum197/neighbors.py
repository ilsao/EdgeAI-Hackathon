"""Same-document nonlocal regression, using disjoint RACE calibration articles."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from fd import f
from shared185 import OLD
from thermal_dev import groups
from training import examples
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent


def folder(job):
    root = f.WORK / "spectrum197" / str(job)
    root.mkdir(exist_ok=True, parents=True)
    return root


def held_queries(obj, kv, ids, suffixes):
    # Each branch has the full context and only its own causal suffix.
    n = ids.numel()
    tokens = ids.new_tensor([[i for s in suffixes for i in s]])
    lens = ids.new_tensor([len(s) for s in suffixes])
    pos = torch.cat([torch.arange(len(s), device=ids.device) for s in suffixes])
    seq = torch.arange(len(suffixes), device=ids.device).repeat_interleave(lens)
    causal = (seq[None, :] == seq[:, None]) & (pos[None, :] <= pos[:, None])
    mask = torch.nn.functional.pad(causal, (n, 0), value=True)[None, None]
    keep = torch.nonzero(((pos + 16) >= lens[seq]) | ((pos % 4) == 0)).flatten()
    pos = pos[None] + n
    cache_pos = torch.arange(tokens.size(1), device=ids.device) + n
    cache = DynamicCache.from_legacy_cache(kv)
    n = ids.numel()
    visible = mask[0, 0, keep, n:].repeat(4, 1)
    samples = []
    with ExitStack() as stack:

        def observe(m, args, kw, _out):
            h = kw["hidden_states"]
            q = m.q_norm(m.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
            co, si = kw["position_embeddings"]
            a, b = q.chunk(2, -1)
            q = (q * co[:, None] + torch.cat((-b, a), -1) * si[:, None])[0]
            q = q[:, keep].reshape(8, -1, 128)
            k = cache.layers[m.layer_idx].keys[0, :, n:]
            z = (q @ k.transpose(1, 2)).float() / 128**0.5
            z.masked_fill_(~visible, -torch.inf)
            samples.append((q, z.logsumexp(-1)))

        for block in obj.model.model.layers:
            handle = block.self_attn.register_forward_hook(observe, with_kwargs=True)
            stack.callback(handle.remove)
        obj.model.model(
            input_ids=tokens,
            position_ids=pos,
            cache_position=cache_pos,
            attention_mask={"full_attention": mask},
            past_key_values=cache,
            use_cache=True,
        )
    return samples


def closest(latent):
    n = len(latent)
    x = (
        (torch.nn.functional.normalize(latent.float(), dim=-1) * 384)
        .round()
        .clamp(-120, 120)
    )
    idx = torch.arange(n, device=latent.device)
    nearest = []
    for start in range(0, n, 512):
        score = x[start : start + 512] @ x.T
        score.masked_fill_(idx[start : start + 512, None] == idx[None, :], -2.0e5)
        score[:, :4] = score[:, -4:] = -2.0e5
        nearest.append(((score.long() << 16) + idx).topk(8, dim=1).values)
    order = torch.cat(nearest, 0)
    return order & 65535, (order >> 16).float() / 147456.0


def row_inputs(kh, vh, pred, mask, ids, sim, pos, rotary):
    v = vh[0].float()
    sd, mean = torch.std_mean(v[:, 4:-4], 1, keepdim=True)
    scale = sd.square().mean(2, True).sqrt().clamp_min(1.0e-6)
    a = ((v - mean) / scale).clamp(-6, 6)
    b = (pred - pred[:, 4:-4].mean(1, True)) / scale
    r = (a - b).clamp(-6, 6)
    # Infer repeat confidence from K agreement after undoing RoPE.
    k = rotary(kh[0], pos, True)
    k = torch.nn.functional.normalize(k - k[:, 4:-4].mean(1, True), dim=-1)
    q = (k[:, :, None, :] * k[:, ids]).sum(-1)
    available = (mask == 1)[:, ids]
    weights = (sim[None] * 12 + q * 4).softmax(-1)
    confident = (q * weights).sum(-1, True)
    stats = (weights * available).sum(-1, True)

    def avg(x, filter_rows=False):
        w = weights
        if filter_rows:
            w = w * available / stats.clamp_min(0.25)
        return (w.unsqueeze(-1) * x[:, ids]).sum(2)

    blended = avg(a) - a
    signal = avg(r, True)
    neighbor = avg(b) - b
    uncertainty = sim[:, :1] * 2.0 - 1.0
    pq = (mask == 1)[:, :, None]
    sparse = (mask == 0)[:, :, None]
    directional = [
        blended,
        signal,
        neighbor,
        signal * confident,
        blended * confident,
        signal * uncertainty,
    ]
    inputs = [a, r, *directional]
    return [t * select for select in [pq, sparse] for t in inputs], scale


def columns(obj, data, layers):
    g = obj.finalize.__globals__
    side = data[0][0][1]
    idx, sim = closest(g["normalized"](obj, side))
    mask = groups(data)
    pos = torch.arange(len(idx), device=idx.device)
    for j, ((kh, vh, _), (_, pred)) in enumerate(
        zip(layers, g["predicted"](obj, side))
    ):
        yield row_inputs(kh, vh, pred, mask[j], idx, sim, pos, g["rotary"])


def correct(layers, rows, params):
    out = []
    for j, ((k, v, m), (inputs, scale)) in enumerate(zip(layers, rows)):
        weights = params[j]
        shift = torch.zeros_like(inputs[0])
        for p, x in zip(weights.unbind(1), inputs):
            shift += p[:, None, None] * x
        out.append((k, (v.float() + shift.clamp(-0.6, 0.6) * scale).bfloat16(), m))
    return out


def gram(items):
    cols = torch.stack([a.flatten(1) for a in items], dim=1)
    return cols @ cols.transpose(1, 2)


@torch.inference_mode()
def train(count):
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = f.codec(OLD.parent / "key196/compress.py", 1, model, tok)
    total = torch.zeros((36, 2, 8, 17, 17), device="cuda", dtype=torch.float64)
    for it, (prefix, suffixes) in enumerate(examples(tok, f.shard, count, seed=772361)):
        ids = torch.tensor([prefix], device="cuda")
        _, kv, q = f.prefill(model, ids, 32)
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": ids.numel()})
        inner = obj.inner_packet(packet)
        layers = obj.decompress(packet)
        held = held_queries(obj, kv, ids, suffixes)
        for j, ((x, s), (k, v), (kh, vh, _), (query, norm)) in enumerate(
            zip(columns(obj, inner, layers), kv, layers, held)
        ):

            def read(key, query=query, norm=norm):
                z = (query @ key[0].transpose(1, 2)).float() / 128**0.5
                return (
                    (z - torch.logaddexp(z.logsumexp(-1), norm)[:, :, None])
                    .exp()
                    .bfloat16()
                )

            a = read(k)
            b = read(kh)
            miss = ((v[0].float() - vh[0].float()) / s).clamp(-5, 5)
            err = ((a @ v[0]).float() - (b @ vh[0]).float()) / s
            total[j, 0] += gram([*x, miss])
            total[j, 1] += gram([(b @ z.bfloat16()).float() for z in x] + [err])
            del x
        assert not f.hooks(model)
        print(it, len(prefix), float(total[:, 1, :, :, -1].abs().mean()), flush=True)
        del kv, q, layers, packet, inner
    torch.save(total.cpu(), folder(f.job) / f"moments-{f.shard}.pt")


def fit(job):
    gram = sum(
        torch.load(folder(job) / f"moments-{i}.pt", weights_only=True)
        for i in range(16)
    )
    params = {}
    report = {"train": job, "fit": f.job, "arms": {}}
    for name, blend in [("rows", 0.0), ("outputs", 1.0), ("joint", 0.6)]:
        unit = gram / gram[:, :, :, -1:, -1:].clamp_min(0.01)
        mix = unit[:, 0] * (1 - blend) + unit[:, 1] * blend
        xx = mix[:, :, :16, :16]
        xy = mix[:, :, :16, 16:]
        reg = xx.diagonal(dim1=-2, dim2=-1).clamp_min(0.03) * 0.08 + 0.012
        p = (
            torch.linalg.solve(xx + torch.diag_embed(reg), xy)
            .squeeze(-1)
            .clamp(-0.5, 0.5)
        )
        params[name] = p.float()
        gain = []
        for a in gram.unbind(1):
            r = 2 * (a[:, :, :16, -1] * p).sum(-1) - (
                (p[:, :, None] @ a[:, :, :16, :16]) @ p[:, :, :, None]
            ).squeeze(-1).squeeze(-1)
            gain.append(float(r.sum() / a[:, :, -1, -1].sum()))
        report["arms"][name] = {"gains": gain, "rms": float(p.square().mean().sqrt())}
    torch.save(params, folder(job) / "knn.pt")
    print(report)
    (HERE / "results/knn-fit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(int(sys.argv[2]))
    else:
        fit(sys.argv[2])
