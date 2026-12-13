"""Chain independent rANS streams in a shared word vector without changing PQ allocation."""


def interleave(raw):
    def edit(func, *patches):
        nonlocal raw
        i = raw.index("def " + func + "(")
        j = raw.index("\ndef ", i + 1)
        body = raw[i:j]
        for key, value in patches:
            assert body.count(key) == 1, (func, key)
            body = body.replace(key, value)
        raw = raw[:i] + body + raw[j:]

    edit(
        "nibble_model",
        (
            "a, b = hist.cuda().long().unbind(1)",
            "a, b = hist.cuda().long().square().unbind(1)",
        ),
    )
    edit(
        "nibble_encode",
        ("x, lanes=2048", "x, lanes=2048, bank=None"),
        (
            "hist = count.short().cpu()",
            "hist = count.float().sqrt().round().byte().cpu()",
        ),
    )
    edit("edge_encode", ("raw, pred, table", "raw, pred, table, bank=None"))
    for name in ["nibble_encode", "edge_encode"]:
        edit(
            name,
            (
                'state = torch.full((lanes,), 65536, device="cuda", dtype=torch.long)',
                'state = torch.full((lanes,), 65536, device="cuda", dtype=torch.long) if bank is None else (bank[:lanes].cuda().long() & 4294967295)',
            ),
        )
    edit(
        "encode_bitmap",
        ("order=1", "order=1, bank=None"),
        (
            "state = np.full(lanes, 65536, dtype=np.int64)",
            "state = np.full(lanes, 65536, dtype=np.int64) if bank is None else bank[:lanes].numpy().astype(np.int64)&4294967295",
        ),
    )
    edit(
        "decode_bitmap",
        ("n, packet", "n, packet, bank=None"),
        (
            "state = initial.numpy()",
            "if isinstance(initial,int):\n        initial=bank[:initial]\n    state = initial.numpy()",
        ),
        (
            "assert at == len(stream) and (state == 65536).all() and not remain.any()",
            """assert at == len(stream) and not remain.any()
    if bank is None:
        assert (state == 65536).all()
    else:
        bank[:lanes].copy_(torch.from_numpy(state.astype(np.int32)))""",
        ),
    )
    edit(
        "edge_decode",
        ("table, make_tables", "table, make_tables, bank=None"),
        (
            "model = pick.cuda()",
            "if isinstance(seed,int):\n        seed=bank[:seed]\n    model = pick.cuda()",
        ),
        (
            "    v = decoded.flatten()",
            "    if bank is not None:\n        bank[:lanes].copy_(state.int().cpu())\n    v = decoded.flatten()",
        ),
    )
    edit(
        "nibble_decode",
        ("pair, shape", "pair, shape, bank=None"),
        (
            "lanes = len(seed)",
            "if isinstance(seed,int):\n        seed=bank[:seed]\n    lanes = len(seed)",
        ),
        (
            "    return decoded.flatten()",
            "    if bank is not None:\n        bank[:lanes].copy_(state.int().cpu())\n    return decoded.flatten()",
        ),
    )
    edit(
        "mask_decode",
        ("n, mask):", "n, mask, bank=None):"),
        ("decode_bitmap(counts, n, mask)", "decode_bitmap(counts, n, mask, bank)"),
    )
    edit(
        "boundary_unpack",
        ("n, s):", "n, s, bank=None):"),
        ("edge_laws(), ans_tables)", "edge_laws(), ans_tables, bank)"),
    )
    edit(
        "unpack_bytes",
        ("dtype, shape):", "dtype, shape, bank=None):"),
        ("nibble_decode(pair, shape)", "nibble_decode(pair, shape, bank)"),
    )
    edit(
        "unpack_exact",
        (
            "offset = plain_bytes(shift, torch.int8, (36, 8, 128)), scale",
            "offset = (shift if isinstance(shift, torch.Tensor) else plain_bytes(shift, torch.int8, (36, 8, 128))), scale",
        ),
        (
            """    if len(ans) == 2:
        k, v, g = ans_decode(counts, ans, obj.params["dec"])
    else:
        k, v, g = ans
    s, step, scale = scale_decode(steps, n)
    edge = boundary_unpack(pred, obj.params["center"], obj.params["predictor"], n, s)""",
            """    # Undo all accepted fields in reverse order. Never modify the packet.
    bank = ans[0].clone() if len(ans)==2 else None
    detail = unpack_bytes(d, torch.uint8, (-1, 2, 4, 16),bank)
    side = unpack_bytes(code, torch.uint8, (-1, 128),bank)
    sparse=mask_decode(counts,n,mask,bank)
    s, step, scale = scale_decode(steps, n)
    edge = boundary_unpack(pred, obj.params["center"], obj.params["predictor"], n, s,bank)
    if bank is not None:
        k, v, g = ans_decode(counts, (bank,ans[1]), obj.params["dec"])
    else:
        k, v, g = ans""",
        ),
        ("    detail = unpack_bytes(d, torch.uint8, (-1, 2, 4, 16))\n", ""),
        ("mask_decode(counts, n, mask)", "sparse"),
        ("unpack_bytes(code, torch.uint8, (-1, 128))", "side"),
    )
    edit(
        "compact_wire",
        (
            "    fields = list(wire)",
            """    fields = list(wire)
    # The next stream begins at the previous stream's terminal state.
    bank = wire[3][0].clone() if len(wire[3])==2 else None
    if bank is not None:
        fields[3] = (bank,wire[3][1])

    def handoff(packet):
        new_state=packet[-2]
        if bank is None:
            return packet
        return (*packet[:-2], len(new_state),packet[-1])

    def accept(packet):
        if bank is not None:
            bank[:len(packet[-2])].copy_(packet[-2])""",
        ),
        (
            "edge_encode(edge, est, edge_laws())",
            "edge_encode(edge, est, edge_laws(), bank)",
        ),
        ("fields[1][3], encoded", "fields[1][3], handoff(encoded)"),
        ("fields[1] = bundle", "accept(encoded)\n        fields[1] = bundle"),
        ("payload[0][0][0][3])", "payload[0][0][0][3], bank=bank)"),
        (
            "archive_size(candidate) < archive_size(fields[2])",
            "archive_size(handoff(candidate)) < archive_size(fields[2])",
        ),
        (
            "fields[2] = candidate",
            "accept(candidate)\n        fields[2] = handoff(candidate)",
        ),
        ("candidate = nibble_encode(x)", "candidate = nibble_encode(x,bank=bank)"),
        (
            "archive_size(candidate) < archive_size(fields[j])",
            "archive_size(handoff(candidate)) < archive_size(fields[j])",
        ),
        (
            "fields[j] = candidate",
            "accept(candidate)\n                fields[j] = handoff(candidate)",
        ),
    )
    return raw
