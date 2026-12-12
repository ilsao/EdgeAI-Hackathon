"""Encoder-only cross-attention measurements on independent continuations."""

from contextlib import ExitStack

import torch
from transformers import DynamicCache


def queries(obj, kv, ids):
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
                parts[i].append((q, logits.logsumexp(-1)))

            for block in obj.model.model.layers:
                handle = block.self_attn.register_forward_hook(
                    observe, with_kwargs=True
                )
                stack.callback(handle.remove)
            obj.model.model(input_ids=seq_ids, past_key_values=cache, use_cache=True)
        del observe, cache
    return [
        (torch.cat(u, 1), torch.cat(z, 1)) for u, z in (zip(*part) for part in parts)
    ]


def teacher(kv, groups):
    data = []
    for (k, v), (q, z) in zip(kv, groups):
        logits = (q @ k[0].transpose(1, 2)).float() / 128**0.5
        denom = logits.logsumexp(-1)
        prob = (logits - denom[:, :, None]).exp()
        mass = (denom - z).sigmoid()
        moment = prob.bfloat16() @ v[0]
        weight = (prob * mass[:, :, None]).square().mean(1).sqrt()
        peak = (prob * mass[:, :, None]).amax(1)
        strength = v[0].float().norm(dim=-1)
        data.append(
            (
                q,
                z,
                denom,
                moment,
                weight * strength,
                peak * strength / strength.mean().clamp_min(1e-6),
            )
        )
    return data


def fit(layers, obs):
    vals = []
    for (k, v, _), (q, z, denom, moment, _, _) in zip(layers, obs):
        logits = (q @ k[0].transpose(1, 2)).float() / 128**0.5
        total = logits.logsumexp(-1)
        prob = (logits - total[:, :, None]).exp()
        delta = moment.float() - (prob.bfloat16() @ v[0]).float()
        weight = ((denom - z).sigmoid() * (total - z).sigmoid()).sqrt()[:, :, None]
        sink = prob[:, :, :4]
        rest = 1 - sink.sum(-1, True) - prob[:, :, -4:].sum(-1, True)
        A = torch.cat([sink, rest], -1) * weight
        target = delta * weight
        mat = A.transpose(1, 2)
        rhs = mat @ target
        eye = torch.eye(A.size(-1), device=q.device)
        sol = torch.linalg.solve(mat @ A + (q.size(1) * 0.002) * eye, rhs)
        vals.append(sol)
    return vals


def apply(layers, delta, gain):
    for (_, v, _), dv in zip(layers, delta):
        v[0, :, :4] = (v[0, :, :4].float() + gain * dv[:, :4]).bfloat16()
        v[0, :, 4:-4] = (v[0, :, 4:-4].float() + gain * dv[:, 4:5]).bfloat16()
