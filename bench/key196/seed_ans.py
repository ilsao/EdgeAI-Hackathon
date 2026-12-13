"""Piggyback an existing byte stream on the low 16 bits of the initial rANS states."""


def seeded(src):
    def edit(a, b):
        nonlocal src
        assert src.count(a) == 1, a
        src = src.replace(a, b)

    edit(
        "def ans_encode(counts, k, v, gains, enc):",
        "def ans_encode(counts, k, v, gains, enc, initial=None):",
    )
    edit(
        """    entry = enc[rows * 256 + data.view_as(rows).int()]
    freq = (entry >> 12).long()
    start = entry & 4095
    state = torch.full((lanes,), 65536, device="cuda", dtype=torch.long)""",
        """    entry = enc[rows * 256 + data.view_as(rows).int()]
    if initial is None:
        state = torch.full((lanes,), 65536, device="cuda", dtype=torch.long)
    else:
        # A full-width interval is the identity transform on a state.
        if pad:
            entry[-1,-pad:] = 4096 << 12
        state = (initial.view(torch.int16).cuda().long() & 65535) | 65536
    freq = (entry >> 12).long()
    start = entry & 4095""",
    )
    edit(
        "def ans_decode(counts, packed, dec):",
        "def ans_decode(counts, packed, dec, seeded=False):",
    )
    edit(
        "    rows, total, _ = ans_rows(counts, len(seed))",
        "    rows, total, pad = ans_rows(counts, len(seed))",
    )
    edit(
        """        entry = dec[base[j] + m]
        decoded[j] = entry.byte()
        u = (state >> 12) * ((entry >> 20) & 4095) + m - ((entry >> 8) & 4095)
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]
    data = decoded.flatten()[: 15 * total]""",
        """        entry = dec[base[j] + m]
        decoded[j] = entry.byte()
        u = (state >> 12) * ((entry >> 20) & 4095) + m - ((entry >> 8) & 4095)
        if seeded and pad and j == len(rows)-1:
            u[-pad:] = state[-pad:]
        need = u < 65536
        rank = torch.cumsum(need, 0, dtype=torch.int32)
        loaded = stream[at + rank]
        state = torch.where(need, (u << 16) + loaded, u)
        at = at + rank[-1]
    data = decoded.flatten()[: 15 * total]""",
    )
    edit(
        "    return k.contiguous(), v.contiguous(), gains\n",
        "    return k.contiguous(), v.contiguous(), gains, state.short().view(torch.uint8).cpu()\n",
    )
    start = src.index("    shift, scale = offset", src.index("def unpack_exact("))
    end = src.index("    # Undo all accepted", start)
    off = (
        src[start:end]
        .replace("shift, scale = offset", "shift, scale = offset[:2]")
        .replace("scale", "shift_scale")
    )
    src = src[:start] + src[end:]
    edit(
        """        k, v, g = ans_decode(counts, (bank, ans[1]), obj.params["dec"])
    else:
        k, v, g = ans
    idx = (""",
        """        k, v, g, prefix = ans_decode(counts, (bank, ans[1]), obj.params["dec"], len(offset)==3)
    else:
        k, v, g = ans
    if len(offset)==3:
        (flag,rest),shift_scale,_=offset
        offset=(flag,torch.cat((prefix,rest))),shift_scale
"""
        + off
        + "    idx = (",
    )
    edit(
        """    bank = wire[3][0].clone() if len(wire[3]) == 2 else None
    if bank is not None:
        fields[3] = (bank, wire[3][1])""",
        """    bank = None
    shift, scale = fields[-1]
    flag, raw = best_compress(shift)
    fields[-1] = (flag,raw),scale
    if len(wire[3]) == 2:
        bank = wire[3][0].clone()
        fields[3] = (bank, wire[3][1])
        take = 2*len(bank)
        if len(raw) >= take:
            counts,_,_,_,k,v,gains = payload[0][0][0]
            new = ans_encode(counts,k,v,gains,obj.params["enc"],raw[:take])
            if new[1].nbytes + 256 < wire[3][1].nbytes + take:
                fields[3] = new
                bank = new[0]
                fields[-1] = (flag,raw[take:].clone()),scale,True""",
    )
    edit(
        """    shift, scale = fields[-1]
    fields[-1] = best_compress(shift), scale
""",
        "",
    )
    return src
