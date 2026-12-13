"""Install the delayed-query allocator in a frozen sentry192 source string."""

_METHODS = '''
    pq_percent = 70

    def trial_error(self, kv, residual, ix):
        """Compare the three representations in the calibrated K/V metric.

        Only price upgrades on a short list. The first column is the
        estimated fraction of residual energy removed by PQ, the second
        the additional fraction removed by replacing PQ with INT4.
        """
        n = kv[0][0].size(2)
        layer, head, pos = ix // (8 * n), ix // n % 8, ix % n
        lengths = torch.bincount(layer, minlength=36).tolist()
        rows = []
        for pair, other, h, t in zip(
            kv, residual, head.split(lengths), pos.split(lengths)
        ):
            rows.append(torch.stack([x[0, h, t] for x in (*pair, *other)], 1))
        x = torch.cat(rows).float()
        full = x[:, :2].reshape(-1, 2, 4, 32)
        step = (full.abs().amax(-1, True).clamp_min(1e-6) / 7).half()
        fine = ((full / step).round().clamp(-7, 7) * step).bfloat16().float()
        error = (full - fine).flatten(2)
        # The residual is stored after RoPE. Price both errors before RoPE.
        error[:, 0] = rotary(error[:, 0], pos, True)
        x[:, 2] = rotary(x[:, 2], pos, True)
        prices = []
        p = self.params
        for j, key in enumerate(("keys", "values")):
            fractions = []
            for sl in torch.arange(len(ix), device=ix.device).split(256):
                l, h = layer[sl], head[sl]
                a = h + 8 * j
                basis = p["basis"][l, a].float()
                rot = p["rotate"][l, a].float()
                scale = p["scale"][l, a].float()
                r = x[sl, j + 2] - p["mean"][l, a].float()
                raw = (r[:, None] @ basis).squeeze(1)
                detail = (error[sl, j, None] @ basis).squeeze(1)
                z = (raw[:, None] @ rot).squeeze(1) / scale
                book = p[key][l, h].float()
                b, g, _, w = book.shape
                q = z[:, :g*w].reshape(b, w, g).transpose(1, 2)
                sim = (book @ q.unsqueeze(-1)).squeeze(-1)
                code = (2 * sim - book.square().sum(-1)).argmax(-1)
                y = book.gather(2, code[:, :, None, None].expand(-1, -1, 1, w))
                y = y.squeeze(2).transpose(1, 2).flatten(1)
                y = torch.nn.functional.pad(y, (0, 128 - g*w)) * scale
                approx = (rot @ y.unsqueeze(-1)).squeeze(-1)
                gain = raw.norm(dim=1) / approx.norm(dim=1).clamp_min(1e-6)
                gain = (96 * gain).round().clamp(1, 255)
                symbol = (10 * (gain / 88).log2()).round().clamp(0, 15)
                gain = (88 * torch.exp2(0.1 * symbol)).round() / 96
                pq = (raw - gain[:, None] * approx).square().sum(1)
                high = detail.square().sum(1)
                base = raw.square().sum(1).clamp_min(1e-8)
                fractions.append(torch.stack((1 - pq / base, (pq - high) / base), 1))
                del book
            prices.append(torch.cat(fractions))
        return (prices[0] + prices[1]) * 0.5

    def trade_rows(self, kv, residual, rank, stats, budget, available):
        # The shared predictor costs the same for every assignment. The
        # variable costs per head-position are 0, 15 (PQ) or 148 (INT4).
        n = rank.size(-1)
        limit = max(163, int(available * self.pq_percent / 100))
        reference = max(1, int(n * budget / 148))
        probe = stats.clone()
        probe[:, :, :4] = probe[:, :, -4:] = -1
        top, pos = probe.flatten().topk(3 * reference)
        ix = pos.sort().values
        fraction = self.trial_error(kv, residual, ix)

        # Normalize the two importance measures at the old operating point.
        # This is a unit conversion, not a reservation of any INT4 rows.
        flat = rank.view(-1)
        baseline = max(1, (available - 148 * reference) // 15)
        price = flat.topk(baseline, sorted=False).values.min().clamp_min(1e-10)
        probe_price = probe.flatten()[ix] / top[reference - 1].clamp_min(1e-10)
        first = flat[ix] * (2 * fraction[:, 0]).clamp(0.25, 1.75)
        upgrade = price * probe_price * (2 * fraction[:, 1]).clamp(0, 2)

        # Slopes on the upper concave envelope of benefit vs bytes. Where
        # the second slope exceeds the first, buy the full row in one step.
        fused = upgrade > first
        flat[ix] = torch.where(fused, -1.0, first)
        upgrade = torch.where(fused, (15 * first + 133 * upgrade) / 148, upgrade)
        bids = torch.cat((flat, upgrade))
        order = bids.topk(limit // 15).indices
        high = order >= flat.numel()
        which = (order - flat.numel()).clamp_min(0)
        cost = torch.where(high, 133 + 15 * fused[which].int(), 15)
        accepted = high & (cost.cumsum(0) <= limit)
        chosen = ix[which[accepted]]
        if not chosen.numel():
            # The legacy detail stream must contain at least one row.
            chosen = ix[upgrade.argmax().view(1)]
        priority = torch.zeros_like(rank)
        priority.view(-1)[chosen] = 1
        rows = (limit - 148 * chosen.numel()) // 15
        return priority, chosen.numel(), max(1, rows)

'''


def transform(raw: str) -> str:
    """Keep the original packet, decoder, and complete-prompt branch."""
    start = raw.index("    def allocate(")
    end = raw.index("    @torch.inference_mode()", start)
    section = raw[start:end]
    a = section.index("        # More high precision")
    b = section.index("        # Favor positions")
    c = section.index("        rank.view(-1)[picked]")
    replacement = (
        section[:a]
        + section[b:c]
        + """        offset_cost = 36 * 8 * (128 + 2) + 1024
        available = (
            limit - 136 * n - 288 * 2080 - (36 - self.reclaimed) * n
            - 8192 - offset_cost
        )
        if weight < 0.5:
            priority, count, rows = self.trade_rows(
                kv, residual, rank, stats, budget, available
            )
        else:
            count = max(1, int(n * budget / 148))
            priority = stats.clone()
            rows = (available - 148 * count) // 15
        picked, extra = self.detail(kv, priority, count)
"""
        + section[c:]
    )
    return raw[:start] + _METHODS + replacement + raw[end:]
