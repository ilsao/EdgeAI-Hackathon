"""Reuse an unfinished direct probe for long, fully specified prompts.

Generate asp_extended from asp_still, or apply_extended(apply_direct(code))
to a shared-sketch or guide variant. Only the compressor sees the probes.
"""

from build import SUB, swap
from field_build import code_only
from guide_build import HELPER as TRIM


ROUTE = r'''
    # Spend part of the existing PQ budget only if the full chat has not
    # terminated. A zero row cap restores the original direct routing.
    extended_rows = 24
    extended_budget = 48.0
    extended_drop = 0.16
    extended_demand = None
    extended_holdout = 4
    extended_ridge = 1.e-4
    extended_emphasis = 0.6
    extended_margin = 0.02

    @torch.inference_mode()
    def compress(self, kv, queries, info):
        n = kv[0][0].size(2)
        if self.direct_steps and n >= 2048 and self.tok is not None:
            ids = torch.as_tensor(info["input_ids"], device=kv[0][0].device).view(1, -1)
            if ids.numel() == n and complete_prompt(self.tok, ids):
                ready = demand(kv, queries, self.params["demand"])
                short = ready >= self.direct_demand
                threshold = self.direct_demand if self.extended_demand is None else self.extended_demand
                extend = self.extended_rows > 0 and ready >= threshold
                if short or extend:
                    sdpa = torch.nn.attention
                    backend = sdpa.SDPBackend
                    with sdpa.sdpa_kernel([
                        backend.FLASH_ATTENTION, backend.EFFICIENT_ATTENTION, backend.MATH
                    ]):
                        probe = direct_probe(self, kv, ids, extend)
                        if probe is not None:
                            obs, mass, tokens, labels, goal = probe
                            if goal is not None:
                                return self.bridge_compress(kv, queries, info, (obs, tokens, goal))
                            if short:
                                packet = direct_packet(self, kv, ids, obs, mass, tokens, labels)
                                if packet is not None:
                                    return packet
        return self.bridge_compress(kv, queries, info)

'''


EXTENDED = r'''


def extended_cost(model, layers, tokens, goal, split):
    # One batched teacher-forced replay. Compare both candidates with the
    # sequential bf16 predictions already collected by direct_probe.
    pred = local_logits(model, layers, tokens)
    miss = goal.argmax(-1) != pred.argmax(-1)
    kl = (goal.exp() * (goal - pred)).sum(-1).clamp_min(0)
    cost = kl + 0.15 * miss.float()
    average = 0.35 * cost[:4].mean() + 0.65 * cost.mean()
    unseen = cost[split:].mean() if split < tokens.size(1) else average
    matched = (~miss).int().cumprod(0).sum()
    return average, unseen, matched


def extended_packet(obj, packet, payload, rank, limit, probe):
    """Trade low-priority PQ rows for a bounded, teacher-validated V update."""
    obs, tokens, goal = probe
    width = tokens.size(1)
    if width < 4 or obj.old_wire:
        return packet
    _, coeff = packet
    n = rank.size(-1)
    original = archive_size(packet)
    cap = min(original, limit) if limit else original
    # The guide may already have removed some rows to meet its own cap.
    # A delta costs 2 bytes for the index, 64 for INT4 V and 8 for scales.
    row_bytes = 288 * 74
    retained = len(payload[0][0][0][4])
    target = min(int(n * obj.extended_budget), obj.extended_rows * row_bytes)
    drop = min(int(retained * obj.extended_drop),
               int((original - cap + target + 4096) / 13.5) + 128)
    if drop <= 0 or target < row_bytes:
        return packet
    # Recode before fitting. Bitmap, copy probabilities and rANS word counts
    # all depend on the new mask, and the coefficients count toward the cap.
    pruned = trim_residual(payload, rank, drop)
    candidate = ((fast_wire(obj, pruned), None, "parallel"), coeff)
    room = min(target, cap - archive_size(candidate) - 2048)
    split = width - min(max(0, obj.extended_holdout), width // 3)
    count = min(obj.extended_rows, 4 * split, room // row_bytes)
    if count < 2:
        return packet

    # Logical payloads skip entropy decoding but run exactly the decompressor's
    # value transfer and final calibration. Release the original reconstruction
    # before creating the pruned one. No extra per-trial KV clone is necessary.
    base = extended_cost(obj.model, obj.base_decode((payload, coeff)), tokens, goal, split)
    if int(base[2]) == width:
        return packet
    layers = obj.base_decode((pruned, coeff))
    # Fit only on earlier causal steps. Retain the final queries for measuring
    # whether this local correction carries beyond the fitted prefix.
    fit_obs = [
        (q[:, :4 * split], right[:, :4 * split, :split], end[:, :split], y[:, :4 * split])
        for q, right, end, y in obs
    ]
    block = continuation_fit(layers, fit_obs, count, obj.extended_ridge, obj.extended_emphasis)
    result = "extended", candidate, block
    if archive_size(result) > cap:
        return packet
    trial = extended_cost(obj.model, add_delta(layers, block), tokens, goal, split)
    # Never shorten the matching greedy prefix. Reject strong divergence on
    # held-out steps even when the in-sample attention residual is much lower.
    accept = ((trial[2] >= base[2])
              & (trial[0] < (1.0 - obj.extended_margin) * base[0])
              & (trial[1] <= 1.15 * base[1] + 0.015))
    return result if bool(accept) else packet
'''


def apply_extended(code):
    """Transform a direct codec, preserving the delayed-query and EOS paths."""
    a = code.index("    @torch.inference_mode()\n    def compress(self, kv, queries, info):")
    b = code.index("    @torch.inference_mode()\n    def bridge_compress(", a)
    code = code[:a] + ROUTE + code[b:]
    code = swap(code, "    def bridge_compress(self, kv, queries, info):",
                "    def bridge_compress(self, kv, queries, info, probe=None):")
    code = swap(code, "    def decompress(self, packet):", '''    def decompress(self, packet):
        if packet[0] == "extended":
            return add_delta(self.base_decode(packet[1]), packet[2])
        return self.base_decode(packet)

    def base_decode(self, packet):''')

    # The encoder will fit after all normal rate-control passes. Make the
    # untrimmed codec expose its rank just like guide_build does.
    if "def trim_residual(" in code:
        a = code.index("    def bridge_compress(")
        b = code.index("    def encode_packet(", a)
        bridge = code[a:b]
        assert bridge.count("                return packet\n") == 2
        bridge = bridge.replace("                return packet\n", "                break\n")
        code = code[:a] + bridge.rstrip() + '''
        if probe is not None:
            return extended_packet(self, packet, payload, rank, limit, probe)
        return packet

''' + code[b:]
    else:
        code = swap(code, "        payload, coeff = self.encode_packet(kv, queries, info, False)",
                    """        track = [] if probe is not None else None
        payload, coeff = self.encode_packet(kv, queries, info, False, track)""")
        code = swap(code, """        return wire, coeff

    def encode_packet(self, kv, queries, info, tight):""", """        packet = wire, coeff
        if probe is not None:
            return extended_packet(self, packet, payload, track.pop(), 0, probe)
        return packet

    def encode_packet(self, kv, queries, info, tight, track=None):""")
        code = swap(code, "0, 0, tight, ids, groups\n", "0, 0, tight, ids, groups, track\n")
        code = swap(code, "tight, ids, groups):", "tight, ids, groups, track):")
        start = "        while True:\n            counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual, rank, rows)"
        code = swap(code, start, "        if track is not None:\n            track.append(rank)\n" + start)
        code += TRIM

    # Alter only the direct probe. The inherited measure() has a similar loop.
    a = code.index("def direct_packet(")
    b = code.index("# Each 128-channel vector", a)
    src = code[a:b]
    src = swap(src, """def direct_packet(obj, kv, ids):
    probe = direct_probe(obj, kv, ids)
    if probe is None:
        return None
    obs, mass, tokens, labels = probe""",
               "def direct_packet(obj, kv, ids, obs, mass, tokens, labels):")
    src = swap(src, "def direct_probe(obj, kv, ids):", "def direct_probe(obj, kv, ids, extend):")
    src = swap(src, "    labels = []", "    teacher = []\n    goal = None\n    labels = []")
    src = swap(src, "            labels.append(token)", """            if extend:
                teacher.append(out.logits[0, -1])
            labels.append(token)""")
    src = swap(src, "        else:\n            return None", """        else:
            if not extend:
                return None
            goal = torch.stack(teacher).float().log_softmax(-1)""")
    src = swap(src, "torch.cat(labels, dim=1)[0]\n", "torch.cat(labels, dim=1)[0], goal\n")
    code = code[:a] + src + code[b:] + EXTENDED
    compile(code, "compress.py", "exec")
    return code


if __name__ == "__main__":
    parent = "asp_still"
    code = apply_extended((SUB / parent / "compress.py").read_text())
    code_only("asp_extended", code, parent)
