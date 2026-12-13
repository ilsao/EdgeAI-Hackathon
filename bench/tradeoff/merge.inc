def merge_tail(q, z, kept_logits, right, suffix, target, retained):
    """Fit summary rows for evicted softmax mass in the span of probe queries.

    Give similar queries similar weights over the summary rows. Regularized
    least squares first approximates the log partition, then matches the
    attention readout with the ACTUAL quantized keys and retained rows.
    """
    u = q.float() / 128**0.5
    dots = u @ u.transpose(1, 2)
    scale = dots.diagonal(dim1=1, dim2=2).clamp_min(1e-6).rsqrt()
    cos = dots * scale[:, None, :] * scale[:, :, None]
    active = torch.cat((kept_logits, right), dim=-1)
    ratio = (active.logsumexp(-1) - z).exp()
    # Keep a minimum mass to avoid over-amplifying value errors.
    missing = z + (1 - ratio).clamp_min(0.18).log()
    log_basis = (cos * 12).log_softmax(-1) + missing[:, :, None]
    eye = torch.eye(q.size(1), device=q.device)
    k = torch.linalg.solve_ex(dots + 0.002 * eye, log_basis)[0].transpose(1, 2) @ u
    k = k.nan_to_num().clamp(-80, 80)
    keys = put_rows(k, 4)
    logits = (q @ get_rows(keys, 4).transpose(1, 2)).float() / 128**0.5
    p = torch.cat((active, logits), dim=-1).softmax(-1)
    m = active.size(-1)
    design = p[:, :, m:]
    other = torch.cat((retained, suffix.float()), dim=1)
    error = target.float() - p[:, :, :m] @ other
    at = design.transpose(1, 2)
    v = torch.linalg.solve_ex(at @ design + 1e-6 * eye, at @ error)[0]
    return keys, put_rows(v.nan_to_num().clamp(-64, 64), 8)


def check_sparse(model, wire, tokens, labels):
    """Verify a short continuation with the actual rounded packet, in one batch."""
    n = wire[0]
    width = tokens.size(1)
    layers = sparse_decode(wire)
    cut = n - 1
    cache = DynamicCache.from_legacy_cache([(k[:, :, :cut], v[:, :, :cut]) for k, v, _ in layers])
    t = torch.arange(width, device=tokens.device)
    causal = t[:, None] >= t[None]
    with ExitStack() as stack:
        for mod, (_, _, mask) in zip(model.model.layers, layers):
            def mask_prefix(module, args, kw, *, mask=mask):
                allowed = mask[:, :, None, :cut].expand(1, 8, width, cut)
                full = torch.cat((allowed, causal.expand(1, 8, width, width)), -1)
                kw["attention_mask"] = full.repeat_interleave(4, dim=1)
                return args, kw
            h = mod.self_attn.register_forward_pre_hook(mask_prefix, with_kwargs=True)
            stack.callback(h.remove)
        out = model(input_ids=tokens, past_key_values=cache, use_cache=True,
                    cache_position=t + cut, position_ids=t[None] + cut,
                    attention_mask={"full_attention": None}, logits_to_keep=width)
    return bool((out.logits[0].argmax(-1) == labels).all())
