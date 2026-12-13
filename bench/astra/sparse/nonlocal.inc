

def nearby_contexts(obj, side, core):
    """Find reusable positions from the decoded packet alone.

    Compare the current token and a local window in the global latent
    representation. The relative pattern of the selected PQ heads supplies
    a second signal of a position's role in the document. Compute in blocks
    so neither pass needs the square matrix of all pairwise similarities.
    """
    n = core.size(2)
    f = torch.nn.functional.normalize
    z = normalized(obj, side) * obj.params["sigma"].float().sqrt()
    z = f(z - z.mean(0, True), dim=-1)
    # Causal history plus the local right boundary (known article only).
    padded = torch.nn.functional.pad(z, (0, 0, 5, 1))
    previous = padded[4:-2]
    following = padded[6:]
    earlier = sum(padded[j:j + n] for j in range(4))
    role = core.flatten(0, 1).T.float()
    rate = role.mean(0, True)
    role = (role - rate) / (rate + 0.01).pow(0.25)
    context = torch.cat([
        z,
        obj.context_prev * previous,
        obj.context_left * f(earlier, dim=-1),
        obj.context_next * following,
        obj.context_mask * f(role, dim=-1),
    ], -1)
    context = f(context, dim=-1).half()
    donor = core.any((0, 1))
    donor[:4] = donor[-4:] = False
    candidates, similarities = [], []
    width = min(obj.neighborhood, n)
    for start in range(0, n, 512):
        stop = min(n, start + 512)
        # Round to fixed bins and break ties by position. Quantized cosine
        # scores and keys fit in signed int32 for N <= 16384.
        dot = (context[start:stop] @ context.T).float()
        dot[:, ~donor] = -1
        dot[:, start:stop].fill_diagonal_(-1)
        index = torch.arange(n, device=core.device, dtype=torch.int32)
        key = (dot * 32768).round().int() * n + index
        pick = key.topk(width, sorted=False).indices
        candidates.append(pick)
        similarities.append(dot.gather(1, pick))
    return torch.cat(candidates), torch.cat(similarities)


def neighbor_average(obj, support, index, similarity, innovation):
    """Mix a few coded neighbors separately for each KV head."""
    available = support[:, index]
    score = similarity[None].expand_as(available).masked_fill(~available, -1)
    top, offset = score.topk(min(obj.donors, index.size(-1)), sorted=True)
    source = index[None].expand_as(available).gather(2, offset)
    valid = (top >= obj.min_similarity) & ~support[:, :, None]
    w = (top.masked_fill(~valid, -1e4) * obj.sharpness).softmax(-1) * valid
    # Never use another imputed row as a source. Limit temporary gathers
    # to one neighbor per position regardless of the size of the shortlist.
    out = torch.zeros_like(innovation)
    for slot in range(w.size(2)):
        pos = source[:, :, slot].repeat(2, 1)[:, :, None]
        item = innovation.gather(1, pos.expand_as(innovation))
        out.addcmul_(item, w[:, :, slot].repeat(2, 1)[:, :, None])
    peak = top[:, :, 0]
    bucket = (peak >= 0.43).long() + (peak >= 0.70).long()
    return out, bucket.repeat(2, 1), valid[:, :, 0].repeat(2, 1)


def transfer_rows(obj, layers, side, core, *, kv=None, score=None, scale=None):
    """Regress the missing residual on the neighboring residual estimate.

    Each slope is shared by a layer, KV head, stream type (K or V) and
    similarity band. The 36 x 16 x 3 int8 slopes are the only per-document
    side information. No labels, donor lists or original token IDs are sent.
    """
    index, similarity = nearby_contexts(obj, side, core)
    pos = torch.arange(core.size(2), device=core.device)
    fill = torch.tensor([0.1 * obj.fill] * 8 + [obj.vfill] * 8, device=core.device)[:, None, None]
    coefficients = []
    if scale is not None:
        scale = scale.cuda()
    for i, ((k, v, _), prediction) in enumerate(zip(layers, shared(obj, side))):
        obs = torch.cat([rotary(k[0], pos, True), v[0].float()])
        innovation = obs - obj.params["mean"][i, :, None] - prediction * fill
        delta, band, valid = neighbor_average(obj, core[i], index, similarity, innovation)
        if kv is not None:
            target = torch.cat([rotary(kv[i][0][0], pos, True), kv[i][1][0].float()])
            basis = obj.params["basis"][i].float()
            error = (target - obs) @ basis
            step = delta @ basis
            w = score[i] / score[i, :, 4:-4].mean(-1, True).clamp_min(1e-8)
            w = w.sqrt().clamp(0.25, 4.0).repeat(2, 1) * valid

            def pool(x):
                return x.new_zeros(16, 3).scatter_add_(1, band, x)

            numer = pool(w * (error * step).sum(-1))
            denom = pool(w * step.square().sum(-1))
            size = pool(w)
            coeff = numer / denom.clamp_min(1e-8) * (size / (size + 3))
            encoded = (coeff.nan_to_num().clamp(-0.15, 1.25) * 100).round().to(torch.int8)
            coefficients.append(encoded)
        else:
            strength = (scale[i].float() / 100).gather(1, band) * obj.repeat_mix
            adjusted = obs + strength[:, :, None] * delta
            key = rotary(adjusted[:8], pos).bfloat16()
            value = adjusted[8:].bfloat16()
            change = valid & (strength != 0)
            k[0].copy_(torch.where(change[:8, :, None], key, k[0]))
            v[0].copy_(torch.where(change[8:, :, None], value, v[0]))
    if kv is not None:
        return torch.stack(coefficients).cpu()

