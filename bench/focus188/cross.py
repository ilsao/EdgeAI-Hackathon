"""Fit prefix attention including the contribution from the generated suffix."""

import sys
from contextlib import ExitStack

import torch
from fd import inner, run, size
from full import apply, lowrank, normal, projection
from transformers import DynamicCache


def future_queries(obj, kv, ids):
    tok = obj.tok

    def tokens(t):
        return tok.encode(t, add_special_tokens=False)

    tail = tok.apply_chat_template(
        [{"role": "user", "content": "BODY"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split("BODY")[1]
    n = ids.numel()
    seq = ids.flatten().tolist()

    # Mix instruction types and positions. No input matching or label access.
    def quote(f, length):
        start = int(f * n)
        return seq[start : start + length]

    prefixes = [
        tokens(
            "\n\nProvide a concise description of the text above. What happens and why? Include the important names and events."
            + tail
            + "The"
        ),
        tokens("\n\n請根據前文概括重點並指出文中的一項證據。" + tail + "這"),
        tokens(
            "\n\nWho or what is related to the following passage? Give a short answer.\n"
        )
        + quote(0.58, 25)
        + tokens(tail),
        tokens(
            "\n\nWhich item best represents the main idea? Write one choice only.\n1. "
        )
        + quote(0.12, 14)
        + tokens("\n2. ")
        + quote(0.37, 20)
        + tokens("\n3. ")
        + quote(0.84, 19)
        + tokens(tail),
        tokens(
            "\n\nExtract the material following this quote. Return the continuation without commentary:\n"
        )
        + quote(0.22, 18)
        + tokens(tail)
        + quote(0.22, 33)[18:],
        tokens("\n\nConsider these notes:\n")
        + quote(0.64, 43)
        + tokens("\n")
        + quote(0.43, 55)
        + tokens(
            "\n\nDoes the description fit the text? Give a brief justification."
            + tail
            + "Yes"
        ),
    ]
    parts = [[] for _ in kv]
    for s in prefixes:
        cache = DynamicCache.from_legacy_cache(kv)
        seq_ids = ids.new_tensor([s])
        with ExitStack() as stack:

            def observe(mod, args, kw, out, *, cache=cache):
                i = mod.layer_idx
                h = kw["hidden_states"]
                q = mod.q_norm(mod.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)
                co, si = kw["position_embeddings"]
                a, b = q.chunk(2, -1)
                q = (q * co[:, None] + torch.cat((-b, a), -1) * si[:, None])[0].reshape(
                    8, 4, -1, 128
                )
                w = q.size(2)
                keep = torch.arange(0, w, 3, device=q.device)
                keep = torch.unique(
                    torch.cat([keep, torch.arange(max(0, w - 12), w, device=q.device)])
                )
                q = q[:, :, keep].flatten(1, 2)
                k = cache.layers[i].keys[0, :, n:]
                logits = (q @ k.transpose(1, 2)).float() / 128**0.5
                logits.masked_fill_(
                    torch.arange(w, device=q.device)[None, :] > keep.repeat(4)[:, None],
                    -torch.inf,
                )
                tail_mean = (
                    logits.softmax(-1).bfloat16() @ cache.layers[i].values[0, :, n:]
                )
                parts[i].append((q, logits.logsumexp(-1), tail_mean))

            for block in obj.model.model.layers:
                handle = block.self_attn.register_forward_hook(
                    observe, with_kwargs=True
                )
                stack.callback(handle.remove)
            obj.model.model(input_ids=seq_ids, past_key_values=cache, use_cache=True)
        del observe, cache
    result = []
    for part in parts:
        u, z, last = zip(*part)
        left = sum(t.size(1) for t in u[:3])
        result.append((torch.cat(u, 1), torch.cat(z, 1), torch.cat(last, 1), left))
    return result


def folds(rec, kv, probes):
    rows = []
    for (k, v, _), (key, val), (q, z, tail, n) in zip(rec, kv, probes):

        def see(k1, q=q, z=z):
            l = (q @ k1[0].transpose(1, 2)).float() / 128**0.5
            return (l - torch.logaddexp(l.logsumexp(-1), z)[:, :, None]).exp()

        a = see(key)
        b = see(k)
        u, s = projection(v)
        correct = (b.sum(-1, True) - a.sum(-1, True)) * tail.float()
        e = (
            (a.bfloat16() @ val[0]).float() - (b.bfloat16() @ v[0]).float() + correct
        ) / s
        p = b[:, :, 4:-4].contiguous()
        x = torch.cat([p.sum(-1, True) * 1.6, (p.bfloat16() @ u).float()], -1)
        h = torch.cat([x, e], -1)
        rows.append(torch.stack([r.transpose(1, 2) @ r for r in (h[:, :n], h[:, n:])]))
    return torch.cat(rows, dim=1)


def crossfit(covs, reg):
    # For each head, report how well its estimate from three probes
    # predicts the other three independent sets of attention responses.
    norms = []
    dots = []
    for i in range(2):
        h = covs[1 - i]
        sol, _ = normal(covs[i], reg)
        dots.append((sol * h[:, :129, 129:]).sum((1, 2)))
        norms.append((sol * (h[:, :129, :129] @ sol)).sum((1, 2)).clamp_min(0))
    strength = sum(dots) / (sum(norms) + 0.05)
    return (0.10 + 0.85 * strength).nan_to_num().clamp(0.05, 1.0)


def variants(old, obj, kv, q, ids, row):
    _, wire, rec = inner(old, obj, kv, q, ids, row)
    probes = future_queries(obj, kv, ids)
    n = ids.numel()
    free = int(n * 147456 / 185.4) - size(wire) - 4864
    covs = folds(rec, kv, probes)
    total = covs.sum(0)
    confidence = crossfit(covs, 2.0)
    for name, coeff, cap in [
        ("tail", 0.4, 1000000),
        ("whole", 1.0, 1000000),
        ("held", confidence, 1000000),
        ("blend", 0.3 + 0.6 * confidence, 1000000),
        ("thin", confidence, 82000),
    ]:
        block = lowrank(total, min(free, cap), 2.0)
        if isinstance(coeff, torch.Tensor):
            ix, off, (bits, s) = block
            t = coeff[ix.long().cuda()].cpu()
            x = s.clone()
            x[:, 1] *= t[:, None]
            block = ix, off, (bits, x)
            coeff = 1.0
        out = apply([(k, v.clone(), m) for k, v, m in rec], block, coeff)
        yield (
            name,
            out,
            size((wire, block)),
            {"rank": len(block[0]) / 288, "avg": float(confidence.mean())},
        )
        del out


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), variants)
