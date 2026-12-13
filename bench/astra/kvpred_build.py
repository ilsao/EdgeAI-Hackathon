"""Generate asp_kvpred from asp_base and offline kvpred_fit factors."""

from pathlib import Path
import argparse

from build import base, materialize, swap


METHODS = '''    k_only = 0.35
    pred_strength = 1.0
    pred_trade = 1.75
    pred_reinvest = 1.0

    def predict_v(self, layer, head, x):
        # x is the decoded K-PQ innovation in Fisher coordinates, before
        # inverse projection and RoPE. The output uses V's Fisher basis.
        p = self.params
        z = x @ p["kv_left"][layer, head].float()
        y = z @ p["kv_right"][layer, head].float()
        return self.pred_strength * (y + p["kv_bias"][layer, head].float())

    @staticmethod
    def gained(code, gain):
        index = (10 * (gain.float() / 88).log2()).round().clamp(0, 15)
        return code * ((88 * torch.exp2(0.1 * index)).round() / 96)[:, None]

    def prices(self, layer, head, x, real, paired, importance):
        # Estimate the penalty of spending no V symbols at this position.
        # A replay prior prevents a small local advantage from removing
        # the V code of an extremely important row.
        inferred = self.predict_v(layer, head, x)
        drop = (real - inferred).square().sum(-1)
        keep = (real - paired).square().sum(-1)
        baseline = real.square().sum(-1).clamp_min(1e-8)
        ratio = ((drop - keep) / baseline).clamp(-1, 1)
        return importance * (1 + self.pred_trade * (ratio - 0.35)).clamp(0.2, 2.0)

'''


def program():
    raw = base()
    raw = swap(raw, '"""Rate-constrained shared sketch.',
               '"""asp_kvpred. Predict missing V details from K-PQ innovations.')
    raw = swap(raw, "    reserve = 24", "    reserve = 10")
    raw = swap(raw, "    residual_budget = 239", "    residual_budget = 295")
    raw = swap(raw, "    def quantize(", METHODS + "    def quantize(")
    raw = swap(raw, "return code, (gain * 96).round().clamp(1, 255).byte()",
               "return code, (gain * 96).round().clamp(1, 255).byte(), raw, approx")
    raw = swap(raw, "        rows = max(1, int((self.residual_budget*n-self.overhead-138*count)/self.price))",
               """        if not (0 <= self.k_only <= 1 and 0 <= self.pred_reinvest <= 1):
            raise ValueError("bad K-only rate")
        # One bit per selected row signals a missing V stream. Reinvest
        # the savings in additional replay-selected positions.
        cost = self.price - self.pred_reinvest * (6 * self.k_only - 0.125) if self.k_only else self.price
        rows = max(1, int((self.residual_budget*n-self.overhead-138*count)/cost))""")
    raw = swap(raw, "        fields = [[], [], [], []]", """        fields = [[], [], [], []]
        omitted_count = int(self.k_only * rows)
        prices = []""")
    raw = swap(raw, "                    code, gain = self.quantize(",
               "                    code, gain, raw, decoded = self.quantize(")
    raw = swap(raw, "                    fields[j + 2].append(gain)",
               """                    fields[j + 2].append(gain)
                    if omitted_count and omitted_count < rows:
                        innovation = self.gained(decoded, gain)
                        if j == 0:
                            key = innovation
                        else:
                            prices.append(self.prices(layer, h, key, raw, innovation, scores[layer, h, pos]))""")
    raw = swap(raw, """        return (
            counts,
            codes.cpu(),
            step.cpu(),
            packed,
            *(torch.cat(xs).cpu() for xs in fields),
        )""", """        kc, vc, kg, vg = [torch.cat(xs) for xs in fields]
        if omitted_count:
            omit = torch.ones(rows, device=kc.device, dtype=torch.bool)
            if omitted_count < rows:
                omit.zero_()
                idx = torch.cat(prices).topk(omitted_count, largest=False, sorted=False).indices
                omit[idx] = True
            flags = torch.from_numpy(np.packbits(omit.cpu().numpy()))
            vc = vc[~omit].cpu(), flags
            vg.masked_fill_(omit, 132)
        else:
            vc = vc.cpu()
        return counts, codes.cpu(), step.cpu(), packed, kc.cpu(), vc, kg.cpu(), vg.cpu()""")
    raw = swap(raw, "        kc, vc, kg, vg = [t.cuda() for t in streams]",
               """        kc, vc, kg, vg = streams
        kc, kg, vg = kc.cuda(), kg.cuda(), vg.cuda()
        omit = None
        if isinstance(vc, tuple):
            kept, flags = vc
            omit = missing_values(flags, len(kc)).cuda()
            vc = kc.new_zeros(len(kc), 6)
            vc[~omit] = kept.cuda()
        else:
            vc = vc.cuda()""")
    raw = swap(raw, """                    x = (z @ self.params["inverse"][layer, idx].float()) * (
                        gains[sl, None].float() / 96
                    )""", """                    if omit is not None and j == 0:
                        conditional = self.predict_v(layer, h, z * (gains[sl, None].float() / 96))
                    inv = self.params["inverse"][layer, idx].float()
                    x = (z @ inv) * (gains[sl, None].float() / 96)
                    if omit is not None and j == 1:
                        x = torch.where(omit[sl, None], conditional @ inv, x)""")

    # Reorder the independent symbols to K, kept V, gains for conditional
    # packets. The fixed rANS tables remain valid for all three streams.
    raw = swap(raw, "def ans_rows(counts, lanes):",
               """def missing_values(flags, total):
    return torch.from_numpy(np.unpackbits(flags.numpy(), count=total)).bool()


def ans_rows(counts, lanes, flags=None):""")
    raw = swap(raw, "    rows = (groups[:, None] * 15 + chan).flatten()",
               """    rows = groups[:, None] * 15 + chan
    if flags is None:
        rows = rows.flatten()
    else:
        keep = ~missing_values(flags, total).cuda()
        rows = torch.cat([rows[:, :8].flatten(), rows[keep, 8:14].flatten(), rows[:, 14]])""")
    raw = swap(raw, "    rows, _, pad = ans_rows(counts, lanes)",
               """    flags = None
    if isinstance(v, tuple):
        v, flags = v
    rows, _, pad = ans_rows(counts, lanes, flags)""")
    raw = swap(raw, "    data = torch.cat([k, v, gain[:, None]], 1).flatten().cuda()",
               """    if flags is None:
        data = torch.cat([k, v, gain[:, None]], 1).flatten().cuda()
    else:
        data = torch.cat([k.flatten(), v.flatten(), gain]).cuda()""")
    raw = swap(raw, """def ans_decode(counts, packed, dec, seeded=False):
    seed, words = packed
    rows, total, pad = ans_rows(counts, len(seed))""",
               """def ans_decode(counts, packed, dec, seeded=False, flags=None):
    seed, words = packed
    rows, total, pad = ans_rows(counts, len(seed), flags)""")
    raw = swap(raw, """    data = decoded.flatten()[: 15 * total].view(total, 15).cpu()
    k, v, g = data.split([8, 6, 1], dim=1)""",
               """    data = decoded.flatten()[:decoded.numel() - pad].cpu()
    if flags is None:
        k, v, g = data.view(total, 15).split([8, 6, 1], dim=1)
    else:
        k = data[:8*total].view(total, 8)
        v = data[8*total:-total].view(-1, 6)
        g = data[-total:]""")
    raw = swap(raw, "    if sum(t.nbytes for t in ans) >= k.nbytes + v.nbytes + g.nbytes:",
               """    if isinstance(v, tuple):
        if sum(t.nbytes for t in ans) < k.nbytes + v[0].nbytes + g.nbytes:
            ans = (*ans, v[1], "conditional")
        else:
            ans = (k, v, g)
    elif sum(t.nbytes for t in ans) >= k.nbytes + v.nbytes + g.nbytes:""")
    raw = swap(raw, """    else:
        k, v, g = ans
    if len(offset) == 3:""", """    elif len(ans) == 4:
        k, kept, g, _ = ans_decode(counts, ans[:2], obj.params["dec"], flags=ans[2])
        v = kept, ans[2]
    else:
        k, v, g = ans
    if len(offset) == 3:""")
    compile(raw, "compress.py", "exec")
    return raw


def copy_program():
    """Restore the copy model and chained rANS for conditional packets."""
    raw = program()
    raw = swap(raw, '"""asp_kvpred.', '"""asp_kvpc.')
    raw = swap(raw, """    if len(wire[3]) == 2:
        bank = wire[3][0].clone()
        fields[3] = (bank, wire[3][1])""",
               """    if len(wire[3]) in (2, 4):
        bank = wire[3][0].clone()
        fields[3] = (bank, *wire[3][1:])""")
    raw = swap(raw, "                fields[3] = new",
               "                fields[3] = (*new, *wire[3][2:])")
    raw = swap(raw, "    bank = ans[0].clone() if len(ans) == 2 else None",
               """    bank = ans[0].clone() if len(ans) in (2, 4) else None
    flags = ans[2] if len(ans) == 4 else None""")
    raw = swap(raw, """                obj.params, counts, (side, step), sparse, (bank, ans[1]), offset[2]
            )
        else:
            k, v, g, prefix = ans_decode(
                counts, (bank, ans[1]), obj.params["dec"], len(offset) == 3
            )
    elif len(ans) == 4:
        k, kept, g, _ = ans_decode(counts, ans[:2], obj.params["dec"], flags=ans[2])
        v = kept, ans[2]""",
               """                obj.params, counts, (side, step), sparse, (bank, ans[1]), offset[2], flags
            )
        else:
            k, v, g, prefix = ans_decode(
                counts, (bank, ans[1]), obj.params["dec"], len(offset) == 3, flags
            )
        if flags is not None:
            v = v, flags""")

    # Copy references address the full 15-column layout. Assign omitted V
    # slots the identity rANS interval so they use zero bits and decode as
    # literal zero. This preserves valid parent lookups for later symbols.
    raw = swap(raw, "def copy_encode(params, fields, side, initial):",
               """def bypass_values(missing, pad, rows):
    slots = torch.zeros(len(missing), 15, dtype=torch.bool, device=rows.device)
    slots[:, 8:14] = missing.cuda()[:, None]
    return torch.nn.functional.pad(slots.flatten(), (0, pad)).view_as(rows)


def copy_encode(params, fields, side, initial):""")
    raw = swap(raw, "    symbols = torch.cat([k, v, gain[:, None]], 1).cuda()",
               """    missing = None
    if isinstance(v, tuple):
        kept, flags = v
        missing = missing_values(flags, len(k))
        v = kept.new_zeros(len(k), 6)
        v[~missing] = kept
    symbols = torch.cat([k, v, gain[:, None]], 1).cuda()""")
    raw = swap(raw, "    available = torch.ones_like(symbols, dtype=torch.bool)",
               """    available = torch.ones_like(symbols, dtype=torch.bool)
    if missing is not None:
        available[missing.cuda(), 8:14] = False""")
    raw = swap(raw, """    freq = (end - start).long()
    if pad:
        start[-1, -pad:] = 0""",
               """    freq = (end - start).long()
    if missing is not None:
        bypass = bypass_values(missing, pad, rows)
        start.masked_fill_(bypass, 0)
        freq.masked_fill_(bypass, 16384)
    if pad:
        start[-1, -pad:] = 0""")
    raw = swap(raw, "def copy_decode(params, counts, side, mask, packed, table):",
               "def copy_decode(params, counts, side, mask, packed, table, flags=None):")
    raw = swap(raw, "    borders = intervals(table.cuda(), cls, pad, len(seed))",
               """    if flags is not None:
        missing = missing_values(flags, total)
        bypass = bypass_values(missing, pad, rows)
    borders = intervals(table.cuda(), cls, pad, len(seed))""")
    raw = swap(raw, """        u = (state >> 14) * freq + m - start
        if pad and j == len(rows) - 1:""",
               """        u = (state >> 14) * freq + m - start
        if flags is not None:
            decoded[j].masked_fill_(bypass[j], 0)
            u = torch.where(bypass[j], state, u)
        if pad and j == len(rows) - 1:""")
    raw = swap(raw, "    k, v, g = data.byte().cpu().split([8, 6, 1], dim=1)",
               """    k, v, g = data.byte().cpu().split([8, 6, 1], dim=1)
    if flags is not None:
        v = v[~missing]""")
    compile(raw, "compress.py", "exec")
    return raw


def decode_int8(raw):
    """Expand generic calibration assets once, outside the per-document path."""
    return swap(raw, '        self.params.update(center=center, predictor=predictor)',
                '''        self.params.update(center=center, predictor=predictor)
        for key in list(self.params):
            if key.startswith("int8_scale_"):
                name = key.removeprefix("int8_scale_")
                scale = self.params.pop(key)
                q = self.params[name]
                group = q.unflatten(-2, (scale.size(-3), -1))
                self.params[name] = (group.float() * scale.float()).half().view_as(q)''')


def build_int8(asset):
    raw = swap(copy_program(), '"""asp_kvpc.', '"""asp_kvpc8.')
    materialize("asp_kvpc8", decode_int8(raw), asset)


def build(asset, copy=False):
    if copy:
        materialize("asp_kvpc", copy_program(), asset)
    else:
        materialize("asp_kvpred", program(), asset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--copy", action="store_true", help="build the asp_kvpc copy variant")
    mode.add_argument("--int8", action="store_true", help="build asp_kvpc8 with INT8 assets")
    args = parser.parse_args()
    if args.int8:
        build_int8(args.asset)
    else:
        build(args.asset, args.copy)
