"""Build asp_mass with one shared set of synthetic future prompts.

The retrieval heuristic draws on CompressKV (arxiv.org/abs/2606.24467).
Unlike its prompt-window method we use the probes to select query heads
and KVzip replay to locate evidence. The middle-key offset fits softmax
log odds versus the unshifted edges and visible continuation.
"""

from build import base, materialize, swap


METHODS = '''    neighbor_strength = 0.8
    neighbor_radius = 2
    retrieval_heads = 4
    mass_strength = 0.7
    mass_dim = 32
    mass_probes = 160
    mass_ridge = 0.5
    mass_clip = 1.5

    def probe_cache(self, kv, ids):
        """Collect detail priorities, retrieval head scores and mass targets."""
        profiles = future_queries(self, kv, ids, grouped=True)
        peaks, retrieval, training = [], [], []
        # Uniformly sample each of the four GQA queries. The last fifth of
        # each sequence is reserved to check generalization across prompts.
        length = profiles[0][0].size(1)
        m = min(length, 4 * max(8, self.mass_probes // 4))
        subset = torch.arange(m, device=ids.device) * length // m
        for (k, v), (q, z) in zip(kv, profiles):
            logits = (q @ k[0].transpose(1, 2)).float().mul_(128 ** -0.5)
            if self.mass_strength:
                keep = q.index_select(1, subset)
                other = z.index_select(1, subset)
                target = self.mass_odds(logits.index_select(1, subset), other)
                training.append((keep, other, target))
            # z includes just the visible synthetic suffix for each query.
            total = logits.logsumexp(-1)
            prob = logits.sub_(total[..., None]).exp_()
            prob.mul_((total - z).sigmoid()[..., None])
            if self.neighbor_strength:
                # Ignore sink and recent positions. Reward heads that move
                # mass into the body and concentrate it on individual words.
                body = prob[:, :, 32:-64]
                focus = body.sum(-1) * body.amax(-1)
                retrieval.append(focus.view(8, 4, -1).mean(-1))
                del body
            strength = v[0].float().norm(dim=-1)
            peaks.append(prob.amax(1) * strength / strength.mean().clamp_min(1e-6))
            del prob, logits
        selected = None
        if self.neighbor_strength:
            scores = torch.stack(retrieval).flatten(1)
            strength, idx = scores.topk(self.retrieval_heads, dim=1, sorted=False)
            chosen = torch.zeros_like(scores).scatter_(1, idx, strength)
            selected = chosen.view(-1, 8, 4).amax(-1)
            # Suppress the prior when an entire layer barely retrieves.
            selected = (selected / (selected.amax(-1, True) + 0.01)).sqrt()
        return torch.stack(peaks), selected, training

    def protect_neighbors(self, rank, selected):
        # Transfer head identity, not the (potentially unrepresentative)
        # snippet locations of the synthetic prompts, to the full replay.
        x = rank.clamp_min(0)
        x[:, :, :4] = x[:, :, -4:] = 0
        x = x / x[:, :, 4:-4].mean(-1, True).clamp_min(1e-9)
        r = self.neighbor_radius
        nearby = torch.nn.functional.max_pool1d(x, 2 * r + 1, 1, r)
        within = (nearby - x).clamp_min(0) * selected[:, :, None]
        shared = (nearby * selected[:, :, None]).amax(1, keepdim=True)
        support = 0.8 * within + 0.2 * shared
        return rank * (1.0 + self.neighbor_strength * support / (support + 4.0))

    @staticmethod
    def mass_odds(logits, suffix):
        edge = torch.cat((logits[..., :4], logits[..., -4:]), -1).logsumexp(-1)
        return logits[..., 4:-4].logsumexp(-1) - torch.logaddexp(suffix, edge)

    def fit_mass(self, layers, training):
        """Fit one low-frequency post-RoPE key shift per layer and KV head.

        Adding the same shift to every interior key changes its log odds
        against the edges plus suffix by q @ shift / sqrt(d), exactly in
        real arithmetic. Within-interior relative attention is unchanged.
        """
        width = self.mass_dim // 2
        if width < 1 or width > 64 or width * 2 != self.mass_dim:
            raise ValueError("mass_dim must be an even integer in [2, 128]")
        features, targets, weights = [], [], []
        for (k, _, _), (q, z, target) in zip(layers, training):
            logits = (q @ k[0].transpose(1, 2)).float().mul_(128 ** -0.5)
            estimate = self.mass_odds(logits, z)
            del logits
            a, b = target.sigmoid(), estimate.sigmoid()
            # Fisher weighting suppresses probes with saturated attention.
            weights.append(0.01 + a * (1 - a) + b * (1 - b))
            targets.append((target - estimate).clamp(-self.mass_clip, self.mass_clip))
            x = q.unflatten(-1, (2, 64))[..., -width:].flatten(-2)
            features.append(x.float().mul_(128 ** -0.5))
        x = torch.cat(features)
        y = torch.cat(targets).unsqueeze(-1)
        w = torch.cat(weights).unsqueeze(-1)
        group = x.size(1) // 4
        valid = torch.arange(x.size(1), device=x.device) % group >= group - max(1, group // 5)
        train = w * (~valid)[None, :, None]
        xt = (x * train).transpose(1, 2)
        gram = xt @ x
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(1).clamp_min(1e-6)
        eye = torch.eye(self.mass_dim, device=x.device)
        gram += (self.mass_ridge * scale[:, None, None]) * eye
        delta, status = torch.linalg.solve_ex(gram, xt @ y)
        delta = torch.where((status == 0)[:, None, None], delta, 0.0).nan_to_num()
        pred = x @ delta
        test = w * valid[None, :, None]
        gain = ((test * y * pred).sum(1) / (test * pred.square()).sum(1).clamp_min(1e-6))
        # The held-out probes may weaken or disable, never amplify a fit.
        delta = delta.squeeze(-1) * gain.clamp(0, 1) * self.mass_strength
        delta = delta.view(len(layers), 8, self.mass_dim)
        scale = (delta.abs().amax(-1, True).clamp_min(1e-4) / 127).half()
        code = (delta / scale).round().clamp(-127, 127).to(torch.int8)
        return code.cpu(), scale.cpu()

    @staticmethod
    def apply_mass(layers, correction):
        if correction is None:
            return layers
        code, scale = correction
        shift = code.cuda().float() * scale.cuda()
        width = shift.size(-1) // 2
        shift = shift.unflatten(-1, (2, width))
        delta = torch.nn.functional.pad(shift, (64 - width, 0)).flatten(-2)
        for (k, _, _), offset in zip(layers, delta):
            k[0, :, 4:-4].add_(offset[:, None])
        return layers

'''


def program():
    code = base()
    code = swap(code, '"""Rate-constrained shared sketch.',
                '"""asp_mass. Probe-guided replay with softmax mass correction.')
    code = swap(code, "    residual_budget = 239", "    residual_budget = 295")
    code = swap(code, "    reserve = 24", "    reserve = 10")
    code = swap(code, "    def encode_packet(", METHODS + "    def encode_packet(")
    code = swap(code, "def future_queries(obj, kv, ids):",
                "def future_queries(obj, kv, ids, grouped=False):")
    code = swap(code, "    return [\n        (torch.cat(u, 1), torch.cat(z, 1))",
                """    if grouped:
        return [
            (
                torch.cat([q.view(8, 4, -1, 128) for q in u], 2).flatten(1, 2),
                torch.cat([a.view(8, 4, -1) for a in z], 2).flatten(1, 2),
            )
            for u, z in (zip(*part) for part in parts)
        ]
    return [
        (torch.cat(u, 1), torch.cat(z, 1))""")
    code = swap(code, """        if weight < 1:
            broad = sample_future(self, kv, ids)
            peaks = peaks * weight + broad * (1 - weight)
            del broad""", """        selected = training = None
        if self.mass_strength or self.neighbor_strength:
            broad, selected, training = self.probe_cache(kv, ids)
            peaks = peaks * weight + broad * (1 - weight)
            del broad
        elif weight < 1:
            broad = sample_future(self, kv, ids)
            peaks = peaks * weight + broad * (1 - weight)
            del broad""")
    code = swap(code, "self.allocate(kv, *state, peaks, budget, weight, tight, ids)",
                "self.allocate(kv, *state, peaks, budget, weight, tight, ids, selected)")
    code = swap(code, "stats, budget, weight, tight, ids):",
                "stats, budget, weight, tight, ids, selected):")
    code = swap(code, "rows = max(1, int((self.residual_budget*n-self.overhead-138*count)/self.price))",
                """extra_cost = 288 * (self.mass_dim + 2) + 512 if self.mass_strength else 0
        rows = max(1, int((self.residual_budget*n-self.overhead-138*count-extra_cost)/self.price))""")
    code = swap(code, "        rank = rank * boost", """        if selected is not None:
            rank = self.protect_neighbors(rank, selected)
        rank = rank * boost""")
    code = swap(code, "        return wire, block\n\n    def inner_packet(self, packet):",
                """        if self.mass_strength:
            correction = self.fit_mass(self.recover(payload), training)
            return "mass", (wire, block), correction
        return wire, block

    def inner_packet(self, packet):
        if packet[0] == "mass":
            packet = packet[1]""")
    code = swap(code, '        if len(packet) != 2 or packet[0] == "raw":',
                '''        if packet[0] == "mass":
            return "mass", self.repack(packet[1]), packet[2]
        if len(packet) != 2 or packet[0] == "raw":''')
    code = swap(code, "    def decompress(self, packet):",
                '''    def decompress(self, packet):
        correction = None
        if packet[0] == "mass":
            _, packet, correction = packet''')
    code = swap(code, "        return add_delta(self.recover(payload), block)",
                "        return self.apply_mass(add_delta(self.recover(payload), block), correction)")
    return code


if __name__ == "__main__":
    materialize("asp_mass", program())
