"""Reduce transient copies in asp_d250 and the direct/extended variants.

The default preserves the legacy attention block width, BF16 rounding points,
wire format, visible positions and probe lengths. Experiment with block=256
or 512 separately: a different batched matmul shape can change quantization.
"""

from build import SUB, swap
from field_build import code_only
from speed_build import apply as reuse_queries


CACHE = r'''
class _ProbeCache(DynamicCache):
    """Borrow an immutable prefix for compression-only Qwen3 forwards.

    DynamicCache.from_legacy_cache concatenates each tensor with an empty
    tensor before concatenating the replay. Initialize the same DynamicLayer
    metadata with zero-length views instead. No writes go to prefix tensors.
    """
    def __init__(self, pairs, *, drop_last=False, single=False):
        super().__init__(ddp_cache_data=(
            (p[0][:, :, :0], p[1][:, :, :0]) for p in pairs
        ))
        for layer, pair in zip(self.layers, pairs, strict=True):
            k, v = pair[:2]
            layer.keys = k[:, :, :-1] if drop_last else k
            layer.values = v[:, :, :-1] if drop_last else v
        self.single = single

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if not self.single:
            # Autoregressive probes require every previous update. The native
            # implementation rebinds keys/values to newly concatenated tensors.
            return super().update(key_states, value_states, layer_idx, cache_kwargs)
        # An independent teacher-forced pass never reads its appended cache
        # again. Keep just the current suffix for the replay scoring hook.
        layer = self.layers[layer_idx]
        self.tail = key_states
        return (torch.cat([layer.keys, key_states], dim=-2),
                torch.cat([layer.values, value_states], dim=-2))


'''


def _range(code, start, stop, transform):
    a = code.index(start)
    b = code.index(stop, a + len(start))
    return code[:a] + transform(code[a:b]) + code[b:]


def _replay(body):
    body = swap(body, "def importance(self, kv, queries, info):",
                "def importance(self, kv, queries, info, side_out=None):")
    body = swap(body, "                    ids.new_tensor([inst]),", "                    prompt,")
    body = swap(body, "                    ids.new_tensor([suffix]),", "                    end_prompt,")
    body = swap(body, "        for start in range(0, n, 1024):",
                """        del w
        prompt, end_prompt = ids.new_tensor([inst]), ids.new_tensor([suffix])
        cache = _ProbeCache(kv, single=True)
        for start in range(0, n, 1024):""")
    body = swap(body, "            cache = DynamicCache.from_legacy_cache(kv)\n", "")
    body = swap(body, "                keys = cache.layers[index].keys[0]",
                "                keys = kv[index][0][0]")
    body = swap(body, "keys[:, start:stop], keys[:, n:]", "keys[:, start:stop], cache.tail[0]")
    body = swap(body, '                positions = torch.arange(replay.size(1), device="cuda")\n', "")
    body = swap(body, "            current = []", """            positions = torch.arange(replay.size(1), device="cuda")
            current = []""")
    body = swap(body, "            del score_hook, cache", "            del score_hook\n        del cache, grams")
    return swap(body, "features(self, kv, scores)", "features(self, kv, scores, side_out)")


def _features(body):
    body = swap(body, "def features(obj, kv, scores):", "def features(obj, kv, scores, side_out=None):")
    body = swap(body, "    chunks = []", """    chunks = torch.empty((len(kv), 8, n, 41), dtype=torch.float16, device=scores.device)
    if side_out is not None:
        reduced = torch.zeros(n, obj.dim, device=scores.device)""")
    body = swap(body, '        pc = x @ obj.params["basis"][i].float()', '''        pc = x @ obj.params["basis"][i].float()
        if side_out is not None:
            # Identical FP32 projection to encode(). Keep the layer order
            # and cast before the second matmul, just as in that routine.
            y = pc / obj.params["rms"][i, :, None]
            z = y.transpose(0, 1).reshape(n, -1)
            reduced += (z.bfloat16() @ obj.params["map"][i]).float()
            del y, z''')
    return swap(body, "        chunks.append(z.half())\n    return torch.stack(chunks)",
                """        chunks[i].copy_(z)
    if side_out is not None:
        side_out.append(encode_latent(obj, reduced))
    return chunks""")


def _shared(code):
    code = _range(code, "def features(obj,", "def gate(", _features)
    code = swap(code, '    proj = (reduced / obj.params["sigma"]).view(n, -1, 64)',
                '''    return encode_latent(obj, reduced)


def encode_latent(obj, reduced):
    n = reduced.size(0)
    proj = (reduced / obj.params["sigma"]).view(n, -1, 64)''')
    code = swap(code, """        scores = self.importance(kv, queries, info)
        side = encode(self, kv)""", """        side_out = []
        scores = self.importance(kv, queries, info, side_out)
        # A caller providing cached replay scores may skip the feature pass.
        side = side_out[0] if side_out else encode(self, kv)""")
    code = swap(code, """                y = x.clone()
                y[0, :, 4:-4]""", """                y = torch.empty_like(x)
                y[:, :, :4] = x[:, :, :4]
                y[:, :, -4:] = x[:, :, -4:]
                y[0, :, 4:-4]""")
    code = swap(code, "        rank = rank * boost\n",
                "        del r, err, z\n        rank = rank * boost\n")
    code = swap(code, "        picked = torch.cat(gathered)",
                "        picked = torch.cat(gathered)\n        del gathered")
    code = swap(code, "            blocks = real[padpos]",
                "            blocks = real[padpos]\n            del real")
    return code


def _filters(code):
    # Only the fresh reconstruction buffers may be modified. These routines
    # run independently per head or layer. Reductions are computed first.
    code = swap(code, """def adjust(layers, mask, scale):
    results = []
    for i, (k, v, m) in enumerate(layers):
        pair = []""", """def adjust(layers, mask, scale):
    # k and v are newly allocated reconstructions owned by unpack().
    for i, (k, v, m) in enumerate(layers):""")
    code = swap(code, """            pair.append(torch.cat((x[:, :, :4], middle.to(x.dtype), x[:, :, -4:]), 2))
        results.append((*pair, m))
    return results""", """            x[:, :, 4:-4].copy_(middle.to(x.dtype))
    return layers""")
    code = swap(code, "def candidate(parts, layers, params, prior):\n    out = []",
                "def candidate(parts, layers, params, prior):")
    code = swap(code, """        k, v, m = layers[i]
        pair = []
        for a, b in ((k, rotary(y[:8], pos).bfloat16()), (v, y[8:])):
            pair.append(torch.cat((a[:, :, :4], b[None, :, 4:-4], a[:, :, -4:]), 2))
        out.append((*pair, m))
    return out""", """        k, v, m = layers[i]
        k[0, :, 4:-4].copy_(rotary(y[:8], pos).bfloat16()[:, 4:-4])
        v[0, :, 4:-4].copy_(y[8:, 4:-4])
    return layers""")
    code = swap(code, """    out = []
    for i, (x, z, std, sel) in enumerate(parts):""",
                "    for i, (x, z, std, sel) in enumerate(parts):")
    code = swap(code, """        key = torch.cat(
            [
                k[:, :, :4],
                rotary(y[:8, 4:-4], pos[4:-4])[None].bfloat16(),
                k[:, :, -4:],
            ],
            2,
        )
        value = torch.cat([v[:, :, :4], y[None, 8:, 4:-4], v[:, :, -4:]], 2)
        out.append((key, value, m))
    return out""", """        k[0, :, 4:-4].copy_(rotary(y[:8, 4:-4], pos[4:-4]).bfloat16())
        v[0, :, 4:-4].copy_(y[8:, 4:-4])
    return layers""")
    code = swap(code, """def calibrate(layers, scales, coeff):
    out = []
    for i, pair in enumerate(layers):
        items = []""", """def calibrate(layers, scales, coeff):
    for i, pair in enumerate(layers):""")
    code = swap(code, """            items.append(torch.cat([x[:, :, :4], (y + update)[None], x[:, :, -4:]], 2))
        out.append(tuple(items) + tuple(pair[2:]))
    return out""", """            y.add_(update)
    return layers""")
    code = swap(code, """    v=y+(offset*st+factor*y).bfloat16()
    return torch.cat([x[:,:,:4],v[None],x[:,:,-4:]],2)""",
                """    y.add_((offset*st+factor*y).bfloat16())
    return x""")
    return code


def _masks(code):
    # Reuse decoded PQ flags without mutating them. A second mask adds the
    # boundaries and detail rows to the set of legal transfer sources.
    code = swap(code, """def components(obj, packet, layers):
    bits = np.frombuffer(zlib.decompress(packet[0][3].numpy()), dtype=np.uint8)
    masks = torch.from_numpy(np.unpackbits(bits).reshape(36, 8, -1)).cuda().bool()""",
                "def components(obj, packet, layers, masks):")
    code = swap(code, "parts = components(self, (fields, side), layers)",
                "parts = components(self, (fields, side), layers, mask)")
    code = swap(code, """        layers = self.recover(payload)
        if self.repeat_mix:
            transfer_rows(
                self, layers, payload[0][0][1], coded_mask(payload),""",
                """        layers = self.recover(payload)
        sources = coded_mask(payload)
        if self.repeat_mix:
            transfer_rows(
                self, layers, payload[0][0][1], sources,""")
    code = swap(code, "raw=corrected(layers,coded_mask(payload),params)",
                "raw=corrected(layers,sources,params)")
    code = swap(code, """    width = min(obj.neighborhood, n)
    for start in range(0, n, 512):""", """    width = min(obj.neighborhood, n)
    index = torch.arange(n, device=core.device, dtype=torch.int32)
    invalid = ~donor
    for start in range(0, n, 512):""")
    code = swap(code, "        dot[:, ~donor] = -1", "        dot.masked_fill_(invalid[None], -1)")
    return swap(code, """        index = torch.arange(n, device=core.device, dtype=torch.int32)
        key = (dot * 32768)""", """        key = (dot * 32768)""")


def _rotations(code):
    # Dense passes reuse the same positions for all layers. Tables are
    # temporary, recomputed independently on either side of the wire.
    code = swap(code, """def rotary(x, positions, inverse=False):
    freq = positions.float()[:, None] * 1000000 ** (
        -torch.arange(0, 128, 2, device=x.device) / 128
    )
    co, si = freq.cos(), freq.sin()""", """def rotation_table(positions):
    freq = positions.float()[:, None] * 1000000 ** (
        -torch.arange(0, 128, 2, device=positions.device) / 128
    )
    return freq.cos(), freq.sin()


def rotary(x, positions, inverse=False):
    co, si = positions if isinstance(positions, tuple) else rotation_table(positions)""")
    code = swap(code, """def deproject(x, pos):
    freq = pos.float()[:, None] * 1000000 ** (
        -torch.arange(0, 128, 2, device=x.device) / 128
    )
    co, si = freq.cos(), freq.sin()""", """def deproject(x, pos):
    co, si = pos""")
    for first, last in [
        ("    def allocate(", "    def recover("),
        ("    def unpack(", "    def serial_pack("),
        ("def features(", "def gate("),
        ("def encode(", "def encode_latent("),
        ("def predicted(", "def adjust("),
        ("def components(", "def statistics("),
        ("def candidate(", "def decode_features("),
        ("def channel_parts(", "def channels("),
        ("def channels(", "def measure("),
        ("def directions(", "def archive_size("),
        ("def transfer_rows(", "def fast_wire("),
    ]:
        def update(body):
            line, = [s for s in body.splitlines() if s.strip().startswith("pos = torch.arange(")]
            if first == "def features(":
                anchor = '    chunks = torch.empty('
                return swap(body, anchor, "    pos = rotation_table(pos)\n" + anchor)
            if first == "def channels(":
                body = swap(body, "pos[4:-4]", "pos")
                return swap(body, line, line + "\n    pos = rotation_table(pos[4:-4])")
            return swap(body, line, line.replace("= torch.arange(", "= rotation_table(torch.arange(") + ")")
        code = _range(code, first, last, update)
    return code


def _direct(body):
    body = swap(body, """    cache = DynamicCache.from_legacy_cache(
        [(k[:, :, :-1], v[:, :, :-1]) for k, v in kv]
    )""", "    cache = _ProbeCache(kv, drop_last=True)")
    body = swap(body, """        def hook(mod, args, kw, out):
            h = kw["hidden_states"]
            q = mod.q_norm(mod.q_proj(h).view(1, -1, 32, 128)).transpose(1, 2)""",
                """        current = []
        def remember_query(mod, args, out):
            current.append(out)

        def hook(mod, args, kw, out):
            q = current.pop().transpose(1, 2)""")
    body = swap(body, "            h = layer.self_attn.register_forward_hook(hook, with_kwargs=True)",
                """            stack.callback(layer.self_attn.q_norm.register_forward_hook(remember_query).remove)
            h = layer.self_attn.register_forward_hook(hook, with_kwargs=True)""")
    if "goal = None" in body:
        body = swap(body, "            mass.append(logits[:, :, :n-1].logsumexp(-1))",
                    """            # Only the short sparse branch uses the prefix partition.
            if goal is None:
                mass.append(logits[:, :, :n-1].logsumexp(-1))""")
        body = swap(body, "        return obs, torch.cat(mass)",
                    "        return obs, torch.cat(mass) if mass else None")
    return swap(body, """        for t in range(min(16, obj.direct_steps)):
            tokens.append(token)
            pos = token.new_tensor([n - 1 + t])""", """        steps = min(16, obj.direct_steps)
        positions = torch.arange(n - 1, n - 1 + steps, device=ids.device, dtype=ids.dtype)
        for t in range(steps):
            tokens.append(token)
            pos = positions[t:t+1]""")


def _prompt(code):
    code = _range(code, "def direct_probe(", "# Each 128-channel vector", _direct)
    code = swap(code, """    cache = DynamicCache.from_legacy_cache(
        [(k[:, :, :cut], v[:, :, :cut]) for k, v, _ in layers]
    )""", "    cache = _ProbeCache(layers, drop_last=True)")
    code = swap(code, "        stride = 1 if sequential else width",
                """        # Each mask is now captured by its hook. Let the cache
        # release each initial K/V tensor as that layer appends its first row.
        del layers
        stride = 1 if sequential else width""")
    if "def extended_packet(" in code:
        # Skip a redundant entropy-coding pass when the original already
        # matches all probe decisions. The actual byte check is unchanged.
        start = code.index("    # Recode before fitting.")
        stop = code.index("    layers = obj.base_decode((pruned, coeff))", start)
        work = code[start:stop]
        statement = "    split = width - min(max(0, obj.extended_holdout), width // 3)\n"
        work = swap(work, statement, "")
        at = work.index("    # Logical payloads")
        code = code[:start] + statement + work[at:] + work[:at] + code[stop:]
    return code


def apply_accelerate(code):
    code = reuse_queries(code)
    code = swap(code, "    block = 512", """    # Non-default widths may change BF16 GEMM dispatch.
    block = 128""")
    code = swap(code, "class KVCompressor:", CACHE + "class KVCompressor:")
    code = _range(code, "    def importance(self,", "    def select(self,", _replay)
    code = _shared(code)
    code = _filters(code)
    code = _masks(code)
    code = _rotations(code)
    code = swap(code, """    cache = DynamicCache.from_legacy_cache(
        [(p[0][:, :, :-1], p[1][:, :, :-1]) for p in kv]
    )""", "    cache = _ProbeCache(kv, drop_last=True, single=True)")
    if "def direct_probe(" in code:
        code = _prompt(code)
    compile(code, "compress.py", "exec")
    return code


apply = apply_accelerate


if __name__ == "__main__":
    parent = "asp_extended"
    code_only("asp_rapid", apply_accelerate((SUB / parent / "compress.py").read_text()), parent)
