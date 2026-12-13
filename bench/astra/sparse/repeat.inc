

def lexical_rows(ids):
    """Losslessly identify equivalence classes of positions, without vocabulary IDs."""
    raw = ids.detach().cpu().reshape(-1).numpy()
    _, groups = np.unique(raw, return_inverse=True)
    return torch.from_numpy(groups.astype(np.int16))


def gram_groups(labels):
    """Rows belong to the same group if their left contexts match exactly."""
    ids = labels.numpy()
    grams = []
    padded = np.pad(ids, (15, 0), constant_values=-1)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 16)
    for width in (1, 2, 4, 8, 16):
        _, key = np.unique(windows[:, -width:], axis=0, return_inverse=True)
        grams.append(torch.from_numpy(key.reshape(-1)))
    return torch.stack(grams).long().cuda()


def share_budget(rank, groups, power):
    """Expected gain of a group representative versus an independent row.

    For a transferable fraction rho^2 of squared error, one selected row
    saves rho^2 times the sum of scores squared of matching occurrences.
    Additional selections save only the remaining unpredictable parts.
    The longest matching left context determines the nested fraction.
    """
    if not power:
        return rank
    score = rank.flatten(0, 1).clamp_min(0)
    expected = score.square()
    for group, rho2 in zip(groups, (0.075, 0.15, 0.28, 0.44, 0.55)):
        # Credit only the largest remaining opportunity in each group.
        members = group[None].expand_as(score)
        peak = torch.zeros_like(score).scatter_reduce_(1, members, score, reduce="amax")
        winner = score == peak.gather(1, members)
        total = torch.zeros_like(score).scatter_add_(1, members, expected)
        bundled = total.gather(1, members) * winner
        expected.lerp_(bundled, min(0.99, power * rho2))
    return torch.where(rank > 0, expected.sqrt().reshape_as(rank), rank)


def row_sources(groups, core, side):
    """Choose a selected occurrence in the longest matching left context.

    Prefer an occurrence near the centroid in the transmitted integer
    projection. Integer reductions break ties reproducibly across devices.
    No copy chains. Only directly encoded rows can act as donors.
    """
    keep = core.flatten(0, 1).clone()
    n = keep.size(1)
    keep[:, :4] = keep[:, -4:] = False
    positions = torch.arange(n, device=keep.device, dtype=torch.int32)
    donors = torch.zeros_like(keep, dtype=torch.int32)
    depth = torch.zeros_like(keep, dtype=torch.uint8)
    code = side[0].cuda()
    z = torch.stack([code % 16, code // 16], -1).flatten(1).int() - 7
    for j, group in enumerate(groups, 1):
        # Quantize the group centroid with deterministic integer arithmetic.
        centroid = torch.zeros_like(z).index_add_(0, group, z)
        size = torch.zeros_like(positions).index_add_(0, group, torch.ones_like(positions))
        center = torch.div(centroid * 2, size.clamp_min(1)[:, None], rounding_mode="trunc")
        dist = (2 * z - center[group]).square().sum(-1, dtype=torch.int32)
        priority = (65535 - dist.clamp_max(65534)) * n + positions
        members = group[None].expand_as(keep)
        key = (priority * keep).int()
        best = torch.zeros_like(donors).scatter_reduce_(1, members, key, reduce="amax")
        chosen = best.gather(1, members)
        valid = (chosen > 0) & ~core.flatten(0, 1)
        depth.masked_fill_(valid, j)
        donors = torch.where(valid, chosen % n, donors)
    return donors.long().view_as(core), depth.long().view_as(core)


def transfer_rows(obj, layers, side, core, groups, *, kv=None, score=None, scale=None):
    """Learn/apply one ridge coefficient per head, K/V type and match length.

    Transfer only the deviation of coded rows from the generic prediction.
    Rotate K back to its original frame before moving evidence to another
    position, then reapply RoPE at the destination. The decoder accepts only
    serialized IDs, transmitted coefficients and reconstructed cache rows.
    """
    donor, depth = row_sources(groups, core, side)
    n = core.size(2)
    pos = torch.arange(n, device=core.device)
    fill = torch.tensor(
        [0.1 * obj.fill] * 8 + [obj.vfill] * 8, device=core.device
    )[:, None, None]
    coefficients = []
    if scale is not None:
        scale = scale.cuda()
    for i, ((k, v, _), prediction) in enumerate(zip(layers, shared(obj, side))):
        obs = torch.cat([rotary(k[0], pos, True), v[0].float()])
        innovation = obs - obj.params["mean"][i, :, None] - prediction * fill
        index = donor[i].repeat(2, 1)
        delta = innovation.gather(1, index[:, :, None].expand(-1, -1, 128))
        level = depth[i].repeat(2, 1)
        if kv is not None:
            target = torch.cat([rotary(kv[i][0][0], pos, True), kv[i][1][0].float()])
            basis = obj.params["basis"][i].float()
            error = (target - obs) @ basis
            step = delta @ basis
            w = score[i] / score[i, :, 4:-4].mean(-1, True).clamp_min(1e-8)
            w = w.sqrt().clamp(0.25, 4.0).repeat(2, 1)

            def pool(x):
                return x.new_zeros(16, 6).scatter_add_(1, level, x)

            numer = pool(w * (error * step).sum(-1))
            denom = pool(w * step.square().sum(-1))
            support = pool(w)
            coeff = numer / denom.clamp_min(1e-8) * (support / (support + 3))
            coeff[:, 0] = 0
            encoded = (coeff.nan_to_num().clamp(-0.15, 1) * 120).round().to(torch.int8)
            coefficients.append(encoded)
        else:
            encoded = scale[i]
        strength = (encoded.float() / 120).gather(1, level) * obj.repeat_mix
        adjusted = obs + strength[:, :, None] * delta
        key = rotary(adjusted[:8], pos).bfloat16()
        value = adjusted[8:].bfloat16()
        k[0].copy_(torch.where((strength[:8] != 0)[:, :, None], key, k[0]))
        v[0].copy_(torch.where((strength[8:] != 0)[:, :, None], value, v[0]))
    if kv is not None:
        return torch.stack(coefficients).cpu()

