"""Add a verified short-response branch to an asp_bridge-compatible codec.

All continuation probes are local to compress(). Only quantized attention
keys, values, per-group scales and layout metadata are serialized.
"""
from hashlib import sha256

from build import SUB, swap
from field_build import code_only


JOINT_SHA = "037c1a0a5f93921b9453f07a24cea6b96212a9bda491fcb154498254b3584568"
BRIDGE_SHA = "fa9c29ed8618bb5fca71f72438b14ee2203aae5efe3a11bcafb9c04d404e326b"


METHODS = r'''
    # The answer must terminate in this many steps, including EOS.
    direct_steps = 16
    direct_demand = 0.585
    direct_floor = 405
    direct_rank = 0.56
    direct_sequential = True
    direct_retry = True
    sparse_rows = 48
    sparse_bits = 0

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        n = kv[0][0].size(2)
        if self.direct_steps and n >= 2048 and self.tok is not None:
            ids = torch.as_tensor(info["input_ids"], device=kv[0][0].device).view(1, -1)
            if (
                ids.numel() == n
                and complete_prompt(self.tok, ids)
                and demand(kv, queries, self.params["demand"]) >= self.direct_demand
            ):
                # Avoid cuDNN autotuning across a changing attention length.
                # The context restores the caller's flags even on early return.
                sdpa = torch.nn.attention
                backend = sdpa.SDPBackend
                with sdpa.sdpa_kernel([
                    backend.FLASH_ATTENTION, backend.EFFICIENT_ATTENTION, backend.MATH
                ]):
                    packet = direct_packet(self, kv, ids)
                if packet is not None:
                    return packet
        return self.bridge_compress(kv, queries, info)

    @torch.inference_mode()
    def bridge_compress(self, kv, queries, info):
'''


DIRECT = r'''


def complete_prompt(tok, ids):
    # Match the complete assistant header from the non-thinking chat template.
    # A long document with a high concentration of terminal attention alone
    # must still use the delayed-query path.
    text = tok.apply_chat_template(
        [{"role": "user", "content": "BODY"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    tail = text.partition("BODY")[2]
    if not tail.startswith("<|im_end|>\n<|im_start|>assistant\n"):
        return False
    suffix = tok.encode(tail, add_special_tokens=False)
    return bool(suffix) and torch.equal(ids[0, -len(suffix):], ids.new_tensor(suffix))


def direct_packet(obj, kv, ids):
    probe = direct_probe(obj, kv, ids)
    if probe is None:
        return None
    obs, mass, tokens, labels = probe
    n = ids.numel()
    # The inexpensive candidate uses only merged rows and the last KV pair.
    # If it changes any greedy choice, use a second, joint eviction/precision
    # allocation. Check the bytes of the entire packet, including metadata.
    for retry in range(1 + int(obj.direct_retry)):
        wire = sparse_encode(obj, kv, obs, mass, n, retry)
        packet = "direct", wire
        if archive_size(packet) * obj.direct_floor <= n * 147456 and check_sparse(
            obj.model, wire, tokens, labels, obj.direct_sequential
        ):
            return packet
    return None
'''


SPARSE = '''


def sparse_encode(obj, kv, obs, mass, n, retry):
    q, right, suffix, target = [torch.cat(group) for group in zip(*obs)]
    width = q.size(1) // 4
    # 512 raw bytes per head per token. Reserve 272 for the final KV pair
    # and another 48 for counts and torch.save overhead per head.
    available = max(512, int(n * 512 / obj.direct_floor) - 320)
    last = torch.stack([torch.stack([k[0, :, -1], v[0, :, -1]], 1) for k, v in kv])
    last = put_rows(last, 8)
    if retry:
        budget = min(144 * min(obj.sparse_rows, 5 + width), int(0.29 * available))
        counts, data, logits, rounded, total = direct_rows(obj, kv, obs, n, budget)
        active = torch.cat((logits, right), -1)
        remaining = (1 - (active.logsumexp(-1) - total).exp()).clamp_min(0.18)
        missing = total + remaining.log()
        other = torch.cat((rounded, suffix), dim=1)
        room = available - budget
        # At high rates, an extra independent merged row is often worth
        # more than doubling precision on all rows.
        if room >= q.size(1) * 272:
            bits, cost = (8, 8), 272
        elif room >= q.size(1) * 164:
            bits, cost = (4, 8), 208
        else:
            bits, cost = (4, 4), 144
        rank = min(q.size(1), max(4, room // cost))
    else:
        counts, data = None, ()
        active, other, missing = right, suffix, mass
        bits = (4, 4)
        rank = min(q.size(1), available // 144, max(4, int(q.size(1) * obj.direct_rank + 0.5)))
    summary = merge_tail(q, missing, active, target, other, rank, bits)
    return n, counts, data, last, summary


def merge_tail(q, missing, active, target, other, rank, bits):
    """Preserve the omitted log-partition and the weighted attention output.

    Use query directions as representatives. After K has been rounded, solve
    for V against the normalized softmax using those actual quantized keys.
    Both fits give earlier steps in the continuation greater weight.
    """
    u = q.float() / 128**0.5
    dots = u @ u.transpose(1, 2)
    scale = dots.diagonal(dim1=1, dim2=2).clamp_min(1e-6).rsqrt()
    cos = dots * scale[:, None, :] * scale[:, :, None]
    step = torch.arange(q.size(1), device=q.device) // 4
    weight = (1 + step.float()).pow(-0.35)
    if rank < q.size(1):
        # Farthest-first covering, independent for each KV head. Favor
        # directions for which the prefix accounts for substantial mass.
        prior = (missing - torch.logaddexp(missing, active.logsumexp(-1))).exp()
        prior = weight[None] * (0.2 + prior)
        nearest = torch.full_like(prior, 2.)
        columns = []
        for _ in range(rank):
            choice = (prior * nearest).argmax(1, keepdim=True)
            matches = cos.gather(2, choice[:, None].expand(-1, q.size(1), -1))
            columns.append(matches)
            nearest = torch.minimum(nearest, (1 - matches[..., 0]).clamp_min(0))
            nearest.scatter_(1, choice, -1.)
        cos = torch.cat(columns, -1)
    basis = (cos * 12).log_softmax(-1) + missing[:, :, None]
    dual = torch.linalg.solve_ex(dots + torch.diag(0.002 / weight), basis)[0]
    k = dual.transpose(1, 2) @ u
    keys = put_rows(k.nan_to_num().clamp(-80, 80), bits[0])
    logits = (q @ get_rows(keys, bits[0]).transpose(1, 2)).float() / 128**0.5
    p = torch.cat((active, logits), dim=-1).softmax(-1)
    m = active.size(-1)
    design = p[:, :, m:]
    error = target.float() - p[:, :, :m] @ other.float()
    at = design.transpose(1, 2) * weight
    eye = torch.eye(rank, device=q.device)
    v = torch.linalg.solve_ex(at @ design + 1e-6 * eye, at @ error)[0]
    return bits, keys, put_rows(v.nan_to_num().clamp(-64, 64), bits[1])


def sparse_decode(wire):
    n, counts, data, last, (bits, keys, values) = wire
    summary = torch.stack((get_rows(keys, bits[0]), get_rows(values, bits[1])), 2)
    rank = summary.size(1)
    # Unpack in a compact work area, then pad each layer once to preserve
    # absolute positions and compatibility with last-token replay.
    width = int(counts.sum(1).max()) if counts is not None else 0
    device = summary.device
    packed = summary.new_zeros((288, width + rank + 1, 2, 128))
    if counts is not None:
        counts = counts.to(device=device, dtype=torch.long)
        start = width - counts.sum(1)
        begins = start.clone()
        pos = torch.arange(width, device=device)[None]
        for j, precision in enumerate(PRECISIONS):
            end = start + counts[:, j]
            packed[:, :width][(pos >= start[:, None]) & (pos < end[:, None])] = get_rows(data[j], precision)
            start = end
    else:
        begins = torch.zeros(288, dtype=torch.long, device=device)
    packed[:, width:-1] = summary
    packed[:, -1] = get_rows(last, 8).view(288, 2, 128)
    offset = n - packed.size(1)
    visible = torch.arange(n, device=device)[None] >= (begins[:, None] + offset)
    def pad(rows):
        return torch.nn.functional.pad(rows, (0, 0, offset, 0))[None]
    return [
        (pad(pair[:, :, 0]), pad(pair[:, :, 1]), keep[None])
        for pair, keep in zip(packed.view(36, 8, -1, 2, 128), visible.view(36, 8, n))
    ]


def check_sparse(model, wire, tokens, labels, sequential):
    """Check every greedy choice including termination on the rounded KV."""
    cut = wire[0] - 1
    width = tokens.size(1)
    layers = sparse_decode(wire)
    cache = DynamicCache.from_legacy_cache(
        [(k[:, :, :cut], v[:, :, :cut]) for k, v, _ in layers]
    )
    t = torch.arange(width, device=tokens.device)
    causal = t[:, None] >= t[None]
    with ExitStack() as stack:
        for mod, (_, _, mask) in zip(model.model.layers, layers):
            left = mask[:, :, None, :cut]
            if sequential:
                full = torch.nn.functional.pad(left, (0, width), value=True)
            else:
                full = torch.cat((left.expand(1, 8, width, cut), causal.expand(1, 8, width, width)), -1)
            full = full.repeat_interleave(4, dim=1)

            def mask_prefix(module, args, kw, *, full=full):
                kw["attention_mask"] = full[..., :cut + end]
                return args, kw

            h = mod.self_attn.register_forward_pre_hook(mask_prefix, with_kwargs=True)
            stack.callback(h.remove)
        stride = 1 if sequential else width
        for start in range(0, width, stride):
            end = start + stride
            pos = t[start:end] + cut
            out = model(
                input_ids=tokens[:, start:end],
                past_key_values=cache,
                use_cache=True,
                cache_position=pos,
                position_ids=pos[None],
                attention_mask={"full_attention": None},
                logits_to_keep=stride,
            )
            if not torch.equal(out.logits[0].argmax(-1), labels[start:end]):
                return False
    return True
'''


def continuation(joint):
    raw = joint[joint.index("def measure("):joint.index("def fit(")]
    raw = swap(raw, "def measure(obj, kv, ids, extend):", "def direct_probe(obj, kv, ids):")
    raw = swap(raw, "range(64 if extend else obj.steps)", "range(min(16, obj.direct_steps))")
    raw = swap(raw, "                    if extend\n                    else None", "")
    raw = swap(raw, "                break\n", "                break\n        else:\n            return None\n")
    raw = swap(raw, "        stats = []", "        mass = []")
    start = raw.index("            peak = att")
    stop = raw.index("            obs.append", start)
    raw = raw[:start] + "            mass.append(logits[:, :, :n-1].logsumexp(-1))\n" + raw[stop:]
    raw = raw[:raw.index("        return torch.stack(stats)")]
    return raw + """        return obs, torch.cat(mass)

    obs, mass = capture(len(tokens))
    return obs, mass, torch.cat(tokens, dim=1), torch.cat(labels, dim=1)[0]
"""


def row_allocator(joint):
    raw = joint[joint.index("# Each 128-channel vector"):joint.index("def sparse_encode(")]
    raw += "def direct_rows(obj, kv, obs, n, budget):\n"
    raw += joint[joint.index("    count = min(n - 1, budget // 80"):joint.index("    summary = merge_tail(")]
    raw = swap(raw, "    q, right, suffix, y = [torch.cat(seq) for seq in zip(*obs)]", "    q = torch.cat([sample[0] for sample in obs])")
    return raw + "    return torch.stack(counts, 1).short().cpu(), result, a, rounded, torch.cat(norms)\n"


def apply_direct(raw):
    joint = (SUB / "jointkv" / "compress.py").read_text()
    assert sha256(joint.encode()).hexdigest() == JOINT_SHA
    raw = swap(raw, "    @torch.inference_mode()\n    def compress(self, kv, queries, info):\n", METHODS)
    raw = swap(raw, "    def decompress(self, packet):\n", '''    def decompress(self, packet):
        if packet[0] == "direct":
            return sparse_decode(packet[1])
''')
    code = raw.rstrip() + DIRECT + "\n\n" + continuation(joint) + "\n\n" + row_allocator(joint) + SPARSE
    compile(code, "compress.py", "exec")
    return code


def program():
    src = (SUB / "asp_bridge" / "compress.py").read_text()
    assert sha256(src.encode()).hexdigest() == BRIDGE_SHA
    return apply_direct(src)


if __name__ == "__main__":
    code_only("asp_direct", program(), "asp_bridge")
