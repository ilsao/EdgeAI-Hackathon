"""Sparse calibration for Qwen3-8B, based on v13_exact.

Segmented replay coverage trades individual PQ rows against shared latent
precision. For each head, simulated future queries compare alternate eviction
policies after a fit to the original partition function and attention output.
The decoder needs only a self-contained packet and the fixed statistics.
"""

# >>>
    bytes_per_token = {budget}
    detail_bytes = {detail}
    latent_bits = {latent}
    correction = {correction}
    policies = {policies}
    imp_w = 0.2

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        n = kv[0][0].size(2)
        if n < 2048:
            return ("raw", [(k.clone(), v.clone()) for k, v in kv])
        ids = torch.as_tensor(info["input_ids"], device="cuda").reshape(1, -1)
        scores = self.importance(kv, queries, info)
        probes = future_queries(self, kv, ids)
        peaks = probe_peaks(probes, kv)
        cls = self.tclass[ids.flatten().cpu().clamp_max(len(self.tclass) - 1)].cuda()
        boost = torch.where(cls > 0, 2.0, 1.0)
        rank = self.select(scores, 0.5) * boost
        peaks *= boost
        # Choose a small number of high precision rows using future probes.
        detail_count = max(1, self.detail_bytes * n // 148)
        ids4, detail = self.detail(kv, peaks, detail_count)
        anchors = segmented_anchors(rank)
        z = encode(self, kv)
        side, latent = latent_pack(z, self.latent_bits)
        # Recompute the calibrated innovation for the actual quantized sketch.
        residual = []
        pos = torch.arange(n, device="cuda")
        for i, (kp, vp) in enumerate(predicted(self, side)):
            k = (kv[i][0][0].float() - kp).bfloat16()
            v = (kv[i][1][0].float() - vp).bfloat16()
            residual.append((k[None], v[None]))
            x = torch.cat((rotary(k, pos, True), v.float())) - self.params["mean"][i, :, None]
            err = (x @ self.params["basis"][i].float()).norm(dim=-1)
            rel = err / err[:, 4:-4].mean(-1, True).clamp_min(1e-6)
            rank[i] *= rel.reshape(2, 8, n).mean(0).clamp(0.25, 4.0).pow(0.52)

        # Adjust the competition between heads and 64-token segments. A
        # segment maximum gets a soft premium, never an unconditional quota.
        rank.flatten()[ids4] = -1
        grouped = torch.nn.functional.pad(rank, (0, (-n) % 64), value=-1).reshape(288, -1, 64)
        gate = (grouped >= grouped.amax(2, True)).flatten(1)[:, :n]
        rank *= 1.0 + 0.25 * gate.reshape_as(rank).float()
        rank[:, :, :4] = rank[:, :, -4:] = -1
        edge = edge_pack(self, kv)
        # The support, both bias vectors and every scalar scale count.
        reserve = 288 * (1 + 2 * 72) + 4096
        available = n * self.bytes_per_token - archive_size((edge, latent, detail, anchors)) - reserve
        rows = max(1, (available - 13 * n) // 15)
        raw = self.pack(residual, rank, rows)
        del residual
        fields = shrink_packet(raw, rank, available)
        del raw, rank, peaks
        layers = self.reconstruct(edge, side, detail, fields)
        dz = directions(self, kv, layers, scores)
        del layers, scores
        side, latent = latent_pack(z + 0.33 * dz, self.latent_bits)
        layers = self.reconstruct(edge, side, detail, fields)
        support = base_mask(fields, detail, n)
        cuts = anchors.cuda()
        choices, biases = [], []
        for i, (source, rebuilt, probe) in enumerate(zip(kv, layers, probes)):
            candidate = support[i].byte() * 2
            policy, bias = fit_sparse(
                source, rebuilt, probe, torch.maximum(candidate, cuts), self.correction, self.policies
            )
            choices.append(policy)
            biases.append(bias)
        policy = torch.stack(choices).byte().cpu()
        bias = pack4(torch.stack(biases))
        packet = ("sparse", edge, latent, detail, fields, anchors, policy, bias)
        assert archive_size(packet) < n * (self.bytes_per_token + 2)
        return packet

    def reconstruct(self, edge, side, detail, fields):
        counts, packed, k, v, g = fields
        inner = counts, edge_unpack(self, edge), None, packed, k, v, g
        return self.affine(self.unpack(((inner, side), detail)))

    @torch.inference_mode()
    def decompress(self, packet):
        if packet[0] == "raw":
            return [
                (k, v, torch.ones(k.shape[:3], dtype=torch.bool, device=k.device))
                for k, v in packet[1]
            ]
        _, edge, latent, detail, fields, anchors, policy, bias = packet
        side = latent_unpack(latent)
        n = side[0].size(0)
        layers = self.reconstruct(edge, side, detail, fields)
        support = base_mask(fields, detail, n)
        active = support | (anchors.cuda()[None, None] >= policy.cuda()[:, :, None])
        correction = unpack4(bias)
        for i, (k, v, mask) in enumerate(layers):
            mask[0].copy_(active[i])
            for j, x in enumerate((k, v)):
                rows = x[0, :, 4:-4]
                rows.copy_((rows.float() + correction[i, :, j, None]).bfloat16())
        return layers

# >>>


def pack4(x):
    x = x.float().unflatten(-1, (4, 32))
    s = (x.abs().amax(-1, True).clamp_min(1e-5) / 7).half()
    y = ((x / s).round().clamp(-7, 7) + 7).byte()
    return (y[..., ::2] + y[..., 1::2] * 16).cpu(), s.cpu()


def unpack4(data):
    c, s = data
    c = c.cuda()
    y = torch.stack([c % 16, c // 16], -1).flatten(-2)
    return ((y.float() - 7) * s.cuda()).flatten(-2)


def edge_pack(obj, kv):
    edge = torch.stack([
        torch.stack([torch.cat([x[0, :, :4], x[0, :, -4:]], 1) for x in pair])
        for pair in kv
    ]).float()
    first = edge[..., :3, :]
    scale = (first.abs().amax(-1, True).clamp_min(1e-5) / 127).half()
    codes = (first / scale).round().clamp(-127, 127).to(torch.int8).cpu()
    delta = best_compress(codes - obj.params["center"])
    return delta, scale.cpu(), pack4(edge[..., 3:, :])


def edge_unpack(obj, edge):
    delta, scale, tail = edge
    head = obj.params["center"]
    codes = plain_bytes(delta, torch.int8, head.shape) + head
    x = codes.cuda().float() * scale.cuda()
    return torch.cat([x, unpack4(tail)], -2).bfloat16()


def latent_pack(z, bits):
    """Lloyd refinement, then pack each 256-D sketch in 96 or 128 bytes."""
    mx = 2 ** (bits - 1) - 1
    x = z.view(len(z), 4, 1, 64)
    s = x.abs().amax(-1, True).clamp_min(1e-5) / mx
    s = s * s.new_tensor([0.62, 0.80, 0.95, 1.05]).view(1, 1, -1, 1)
    for _ in range(4):
        y = (x / s).round().clamp(-mx, mx + 1)
        s = ((x * y).sum(-1, True) / y.square().sum(-1, True).clamp_min(1.0)).clamp_min(1e-6)
    s = s.half()
    y = (x / s).round().clamp(-mx, mx + 1)
    best = (x - y * s).square().sum(-1).argmin(-1, True)
    step = s.squeeze(-1).gather(-1, best)
    code = (x.squeeze(2) / step).round().clamp(-mx, mx + 1).flatten(1)
    step = step.squeeze(-1).contiguous().cpu()
    v = (code + 7).byte()
    side = (v[:, ::2] + 16 * v[:, 1::2]).cpu(), step
    if bits == 4:
        return side, side
    c = (code + mx).int().view(len(z), 8, 32)
    shift = torch.arange(8, device=z.device, dtype=torch.int32) * 3
    packed = (c << shift[:, None]).sum(1, dtype=torch.int32)
    wire = torch.stack([packed, packed >> 8, packed >> 16], 1).byte().cpu()
    return side, (wire, step)


def latent_unpack(latent):
    raw, step = latent
    if raw.ndim == 2:
        return latent
    a, b, c = raw.cuda().int().unbind(1)
    x = a + (b << 8) + (c << 16)
    shift = torch.arange(8, device=x.device, dtype=torch.int32) * 3
    v = (((x[:, None] >> shift[:, None]) & 7) + 4).flatten(1).byte()
    return (v[:, ::2] + 16 * v[:, 1::2]).cpu(), step


def shrink_packet(raw, rank, available):
    """Prune the cheapest PQ rows until the actual serialized fields fit."""
    counts, _, _, mask, k, v, kg, vg = raw

    def shrink(g):
        return (10 * (g.float() / 88).log2()).round().clamp(0, 15).byte()

    gains = 16 * shrink(kg) + shrink(vg)
    indices = None
    while True:
        g = standardize_bytes(zlib.compress(gains.numpy(), 1))
        fields = (counts, mask, k, v, g)
        cost = archive_size(fields)
        if cost <= available:
            return fields
        remaining = len(k) - max(128, (cost - available + 11) // 12)
        if remaining <= 0:
            raise ValueError("Insufficient budget for this input")
        if indices is None:
            indices = unpack_mask(mask).flatten().nonzero().flatten()
        scores = rank.flatten()[indices.cuda()]
        take = scores.topk(remaining, sorted=False).indices.sort().values.cpu()
        indices = indices[take]
        k, v, gains = k[take], v[take], gains[take]
        keep = torch.zeros(rank.numel(), dtype=torch.bool)
        keep[indices] = True
        counts = keep.view_as(rank).sum(-1).tolist()
        mask = standardize_bytes(zlib.compress(np.packbits(keep.numpy()), 1))


def unpack_mask(mask):
    bits = np.frombuffer(zlib.decompress(mask.numpy()), dtype=np.uint8)
    return torch.from_numpy(np.unpackbits(bits).reshape(36, 8, -1)).bool()


def base_mask(fields, detail, n):
    core = unpack_mask(fields[1]).cuda()
    core[:, :, :4] = core[:, :, -4:] = True
    core.view(-1)[detail[0].cuda().long()] = True
    return core


def segmented_anchors(scores):
    # Each segment retains at least two globally useful positions plus
    # every high-precision row selected for the individual KV head.
    scale = scores[:, :, 4:-4].mean(-1, True).clamp_min(1e-9)
    strength = (scores.clamp_min(0) / scale).log1p().mean((0, 1))
    n = len(strength)
    scores = torch.nn.functional.pad(strength, (0, (-n) % 16), value=-1).view(-1, 16)
    ranking = scores.argsort(-1, descending=True).argsort(-1).flatten()[:n]
    return ((ranking < 8).byte() + (ranking < 2).byte()).cpu()


def probe_peaks(probes, kv):
    scores = []
    for i, ((q, tail_z, _), (k, v)) in enumerate(zip(probes, kv)):
        logits = (q @ k[0].transpose(1, 2)).float() / 128**0.5
        total = torch.logaddexp(logits.logsumexp(-1), tail_z)
        peak = (logits - total[:, :, None]).amax(1).exp()
        strength = v[0].float().norm(dim=-1)
        scores.append(peak * strength / strength.mean().clamp_min(1e-6))
        del logits
    return torch.stack(scores)



def fit_sparse(source, rebuilt, probe, quality, strength, count):
    """Compare three supports in the coordinates used by softmax.

    Suppose E is the mass of protected edges and the query suffix, M the
    retained middle mass, both expressed relative to a common Z0. Shifting
    central keys by c changes the log partition by log(E + M exp(q.c)).
    Linearize at c=0, fit over probe queries, then evaluate the nonlinear
    partition exactly. A second ridge fit shifts central values by d to
    minimize readout error. A disjoint probe subset also scores each policy.
    """
    q, suffix_z, suffix_y = probe
    # Keep members of all four GQA groups. Bound quadratic temporaries on 16k.
    width = min(256, q.size(1))
    idx = torch.arange(width, device=q.device) * q.size(1) // width
    q, suffix_z, suffix_y = q[:, idx], suffix_z[:, idx], suffix_y[:, idx].float()
    keys, values = (x[0] for x in source)
    k, v, _ = rebuilt
    x = q.float() / 128**0.5
    logits = (q @ keys.transpose(1, 2)).float() / 128**0.5
    truth = torch.logaddexp(logits.logsumexp(-1), suffix_z)
    prob = (logits - truth[:, :, None]).exp()
    goal = (prob.bfloat16() @ values).float() + (suffix_z - truth).exp()[:, :, None] * suffix_y
    del prob, logits
    logits = (q @ k[0].transpose(1, 2)).float() / 128**0.5
    z0 = torch.logaddexp(logits.logsumexp(-1), suffix_z)
    p = (logits - z0[:, :, None]).exp()
    del logits
    tail_p = (suffix_z - z0).exp()
    const_mass = p[:, :, :4].sum(-1) + p[:, :, -4:].sum(-1) + tail_p
    const_out = (
        p[:, :, :4] @ v[0, :, :4].float()
        + p[:, :, -4:] @ v[0, :, -4:].float()
        + tail_p[:, :, None] * suffix_y
    )
    body = p[:, :, 4:-4]
    body_v = v[0, :, 4:-4]
    total, out = [], []
    for level in range(count):
        active = body if level == 0 else body * (quality[:, None, 4:-4] >= level)
        total.append(active.sum(-1))
        out.append((active.bfloat16() @ body_v).float())
    mass, y = torch.stack(total), torch.stack(out)
    # Damped normal equations for the partition Jacobian. Sample forward
    # positions uniformly for an out-of-sample policy comparison.
    train = (torch.arange(width, device=x.device) % 4 != 2).float()
    den = (mass + const_mass).clamp_min(1e-9)
    alpha = mass / den
    aim = (truth - z0 - den.log()).clamp(-2, 2)
    a = alpha[..., None] * x * train[:, None]
    at = a.transpose(-2, -1)
    h = at @ a
    reg = 0.10 + 1.8 * h.diagonal(dim1=-2, dim2=-1).mean(-1)
    h += reg[..., None, None] * torch.eye(128, device=x.device)
    key = torch.linalg.solve_ex(h, at @ aim.unsqueeze(-1))[0].squeeze(-1).nan_to_num()
    key = key * (2.5 / key.norm(dim=-1, keepdim=True).clamp_min(2.5)) * strength
    key = unpack4_gpu(key)
    power = (x * key[:, :, None]).sum(-1).clamp(-12, 12).exp()
    calibrated = (mass * power + const_mass).clamp_min(1e-9)
    observed = (const_out + y * power[..., None]) / calibrated[..., None]
    weight = (mass * power / calibrated).unsqueeze(-1)
    error = goal - observed
    numerator = (error * weight * train[:, None]).sum(-2)
    divisor = (weight.square() * train[:, None]).sum(-2) + 0.5
    value = numerator / divisor
    norm = values.float().norm(dim=-1).mean(-1)[None, :, None] * 0.3
    value *= norm / value.norm(dim=-1, keepdim=True).clamp_min(1e-6).maximum(norm)
    value = unpack4_gpu(value * strength)
    # Penalize residual mass error, report both held-out and training risk.
    square = (error - value[:, :, None] * weight).square().sum(-1)
    bias = (calibrated.log() + z0 - truth).clamp(-3, 3).square()
    risk = (square + 0.035 * bias * norm.square()) * (2 - train)
    selected = risk.mean(-1).argmin(0)
    heads = torch.arange(8, device=q.device)
    return selected, torch.stack([key[selected, heads], value[selected, heads]], 1)


def unpack4_gpu(x):
    # Same rounding as pack4/unpack4, without synchronizing during policy search.
    y = x.unflatten(-1, (4, 32))
    s = (y.abs().amax(-1, True).clamp_min(1e-5) / 7).half()
    return ((y / s).round().clamp(-7, 7) * s).flatten(-2)

