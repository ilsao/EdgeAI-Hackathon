"""Compare ordering of latent transfer and low-rank compensation."""

from contextlib import ExitStack

import torch
from compact import flatten_fields
from fd import size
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
                conditional = (
                    logits.softmax(-1).bfloat16() @ cache.layers[i].values[0, :, n:]
                )
                parts[i].append((q, logits.logsumexp(-1), conditional))

            for block in obj.model.model.layers:
                handle = block.self_attn.register_forward_hook(
                    observe, with_kwargs=True
                )
                stack.callback(handle.remove)
            obj.model.model(input_ids=seq_ids, past_key_values=cache, use_cache=True)
        del observe, cache
    return [
        (torch.cat(u, 1), torch.cat(z, 1), torch.cat(w, 1))
        for u, z, w in (zip(*part) for part in parts)
    ]


def projection(x):
    v = x[0, :, 4:-4].float()
    avg = v.mean(1, True)
    std = (v - avg).square().mean((1, 2), True).sqrt().clamp_min(1.0e-5)
    return ((v - avg) / std).clamp(-5, 5).bfloat16(), std


def collect_response(rec, kv, probes):
    rows = []
    for (k, v, m), (key, val), (q, z, conditional) in zip(rec, kv, probes):

        def see(k1, q=q, z=z):
            l = (q @ k1[0].transpose(1, 2)).float() / 128**0.5
            normal = torch.logaddexp(l.logsumexp(-1), z)
            return (l - normal[:, :, None]).exp(), (z - normal).exp()

        a, sa = see(key)
        b, sb = see(k)
        u, s = projection(v)
        # Correct deviations of the attention output. Center slice is shared
        # across all interior positions, leaving the protected edges unchanged.
        e = ((a.bfloat16() @ val[0]).float() - (b.bfloat16() @ v[0]).float()) / s
        e = e + (sa - sb)[:, :, None] * conditional.float() / s
        p = b[:, :, 4:-4].contiguous()
        x = torch.cat([p.sum(-1, True) * 1.6, (p.bfloat16() @ u).float()], -1)
        h = torch.cat([x, e], -1)
        rows.append(h.transpose(1, 2) @ h)
    return torch.cat(rows)


def quotes(obj, ids, groups):
    tok = obj.tok

    def enc(t):
        return tok.encode(t, add_special_tokens=False)

    tail = enc(
        tok.apply_chat_template(
            [{"role": "user", "content": "TEXT"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ).split("TEXT")[1]
    )
    seq = ids.flatten().tolist()
    n = ids.numel()
    prompt = enc("\n\nContinue this quote from the text, word for word.\n")
    chunks = []
    for group in groups:
        for j in range(6):
            # Disjoint subintervals from each sixth. Use only positions and prefix length.
            offset = ((j * 3 + group * 5) % 7 + 1) / 8
            start = int((j + offset) * n / 6)
            clip = seq[start : start + 33]
            chunks.append(prompt + clip[:22] + tail + clip[22:])
    length = len(chunks[0])
    tokens = ids.new_tensor(chunks).reshape(1, -1)
    index = torch.arange(tokens.size(1), device=ids.device)
    local = (index[:, None] // length == index[None, :] // length) & (
        index[None, :] <= index[:, None]
    )
    mask = torch.nn.functional.pad(local, (n, 0), value=True)
    keep = index.view(-1, length)[:, -12:].flatten()
    return tokens, (index % length + n)[None], mask[None, None], keep, index + n


def readbacks(obj, kv, ids):
    # Each branch has the full context and only its own causal suffix.
    tokens, pos, mask, keep, cache_pos = quotes(obj, ids, (0, 1))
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
            conditional = (
                z.softmax(-1).bfloat16() @ cache.layers[m.layer_idx].values[0, :, n:]
            )
            samples.append((q, z.logsumexp(-1), conditional))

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


def response_tests(kv, layers, pred, probes, echoes):
    rows = []
    for (k, v), (kh, vh, _), (kp, vp, _), fst, snd in zip(
        kv, layers, pred, probes, echoes
    ):
        family = []
        for q, z, conditional in (fst, snd):

            def read(keys, q=q, z=z):
                t = (q @ keys[0].transpose(1, 2)).float() / 128**0.5
                total = torch.logaddexp(t.logsumexp(-1), z)
                return t - total[:, :, None], z - total

            # KL improvement between original and corrected Keys, including
            # the aggregate probability of the competing suffix.
            la, lr = read(k)
            a = la.exp()
            ar = lr.exp()
            expected = (a.bfloat16() @ v[0]).float()

            def compare(
                key,
                val,
                a=a,
                ar=ar,
                expected=expected,
                read=read,
                conditional=conditional,
            ):
                logp, logs = read(key)
                p = logp.exp()
                logprob = (a * logp).sum(-1) + ar * logs
                e = (
                    expected
                    - (p.bfloat16() @ val[0]).float()
                    + (ar - logs.exp())[:, :, None] * conditional.float()
                )
                return e.square().mean(-1), logprob

            e0, l0 = compare(kh, vh)
            e1, l1 = compare(kp, vp)
            d = e0 - e1
            family.append(
                torch.stack((d.sum(1), d.square().sum(1), (l1 - l0).sum(1)), -1)
            )
            del a
        rows.append(torch.stack(family, 1))
    tests = torch.stack(rows)
    gain, _, likelihood = tests.unbind(-1)
    return (gain.amin(-1) > 0) & (likelihood.sum(-1) > 0)


def compact_block(g, cov, room):
    h, shift, (code, ss) = g["lowrank"](cov, room, 2.0)
    return h, shift, ((g["best_compress"](code) if code.numel() else (False, code)), ss)


def views(obj, kv, ids, data, wire, room, baseline=None, experiments=None):
    # A single visible prefix is shared by every method, including both controls.
    g = obj.finalize.__globals__
    base = obj.recover(data)
    if room <= 2560:
        for name in experiments:
            yield name, base, size(flatten_fields((wire, None, False)))
        return
    a = future_queries(obj, kv, ids)
    b = readbacks(obj, kv, ids)
    p = [x[:2] for x in a]
    q = [x[:2] for x in b]
    pred = g["cross_layers"](obj, data, base, g["transfer_weights"](obj.params))
    if "spectrum" in experiments or "consistent" in experiments:
        if baseline is None:
            cov = g["collect"](base, kv, p) + g["collect"](base, kv, q)
            baseline = compact_block(g, cov, room)
            del cov
        old = g["apply"]([(k, v.clone(), m) for k, v, m in base], baseline, 1.0)
        if "spectrum" in experiments:
            yield "spectrum", old, size(flatten_fields((wire, baseline, False)))
        if "consistent" in experiments:
            improved = g["cross_layers"](
                obj, data, old, g["transfer_weights"](obj.params)
            )
            select = g["transfer_tests"](kv, old, improved, p, q)
            yield (
                "consistent",
                g["insert"](old, improved, select),
                size(
                    flatten_fields((g["record_choice"](wire, select), baseline, False))
                ),
            )
            del improved
        del old
    for name in experiments:
        if name in ("spectrum", "consistent"):
            continue
        if name == "offset":
            chosen = torch.zeros(36, 8, device="cuda", dtype=torch.bool)
        elif name == "fold":
            chosen = g["transfer_tests"](kv, base, pred, p, q)
        else:
            assert name == "scope"
            chosen = response_tests(kv, base, pred, a, b)
        live = g["insert"](base, pred, chosen)
        if name == "fold":
            cov = g["collect"](live, kv, p) + g["collect"](live, kv, q)
        else:
            cov = collect_response(live, kv, a) + collect_response(live, kv, b)
        block = compact_block(g, cov, room)
        del cov
        use = g["record_choice"](wire, chosen)
        out = g["apply"](live, block, 1.0)
        yield name, out, size(flatten_fields((use, block, False)))
        del live, out, block


def replays(obj, kv, q, ids, names):
    g = obj.finalize.__globals__
    n = ids.numel()
    packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
    if packet[2]:
        same = obj.decompress(packet)
        for name in names:
            yield name, same, size(flatten_fields(packet))
        return
    data = obj.inner_packet(packet)
    raw = g["pack_exact"](obj, data, None)[0]
    room = 1474560 * n // 1854 - size((raw, None)) - 4864
    assert (room > 2560) == (packet[1] is not None)
    wire = g["read_choice"](packet[0])[0]
    yield from views(obj, kv, ids, data, wire, room, packet[1], names)
