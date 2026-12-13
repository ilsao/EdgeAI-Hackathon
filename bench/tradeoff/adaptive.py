"""Joint mixed precision with softmax mass compensation and a dense fallback."""

from pathlib import Path

HERE = Path(__file__).resolve().parent


def adapt(code):
    # Keep sentry192's original gate. Never evict the prompt just because the
    # continuation is short when the future question may still be unknown.
    code = code.replace(
        "        probes = None",
        """        if direct and tokens[0].size(1) <= 16:
            packet = sparse_encode(self, kv, full, n)
            if archive_size(packet) * 300 <= n * 147456 and check_sparse(
                self.model, packet[0], *tokens
            ):
                return packet
            del packet
        probes = None""",
    )
    code = code.replace(
        "        layers = self.recover(self.inner_packet(packet))",
        """        if packet[2] and isinstance(packet[0][0], int):
            return sparse_decode(packet[0])
        layers = self.recover(self.inner_packet(packet))""",
    )
    # Limit total encoder replay and account for the cost of correction rows.
    code = code.replace(
        "range(96 if extend else obj.steps)", "range(64 if extend else obj.steps)"
    )
    code = code.replace("    budget = 128", "    budget = 36")
    code = code.replace(
        "        length = replay_prefix(model, layers, tokens, labels, budget)",
        """        if len(labels) > 16:
            logits = local_logits(model, layers, tokens)
            different = logits.argmax(1) != tokens.new_tensor(labels)
            length = int(torch.where(different.any(), different.int().argmax(), len(labels)))
        else:
            length = replay_prefix(model, layers, tokens, labels, budget)""",
    )
    code = code.replace(
        "max(20, 8 * tokens[0].shape[1])", "max(16, 4 * tokens[0].shape[1])"
    )
    # Shift bytes to precision on high probe-impact rows for long forecasts.
    start = code.index("        if weight < 0.5:\n            priority")
    end = code.index("        picked, extra", start)
    code = (
        code[:start]
        + """        share = self.pq_percent if weight < 0.5 else 48
        priority, count, rows = self.trade_rows(
            kv, residual, rank, stats, budget, available, share
        )
"""
        + code[end:]
    )
    code = code.replace(
        "rank, stats, budget, available):", "rank, stats, budget, available, share):"
    )
    code = code.replace(
        "int(available * self.pq_percent / 100)", "int(available * share / 100)"
    )
    code = code.replace("3 * reference", "min(3 * reference, 10000)")
    code = code.replace("top[reference - 1]", "top[min(reference, len(top)) - 1]")
    code = code.replace("            (full, 3e-5, 0.4),\n", "")
    code = code.replace("            (short, 4e-6, 0.65),\n", "")
    code = code.replace("            (obs, 1e-5, 2.2),\n", "")
    code = code.replace(
        "        for probe, ridge, emph in [(full, 5e-5, 0.5), (obs, 3e-4, 0.5)]:",
        "        for probe, ridge, emph in [(full, 5e-5, 0.5)]:",
    )
    joint = (HERE / "joint.inc").read_text()
    joint = joint.replace(
        "torch.stack((key, value), 2)", "torch.stack((key, value), 2), z"
    )
    joint = joint.replace("scores, pairs = zip", "scores, pairs, norms = zip")
    joint = joint.replace("8 + 3 * width", "5 + width")
    a = joint.index("    p = torch.cat([a, right]")
    b = joint.index("    # Last token", a)
    joint = (
        joint[:a]
        + """    result = []
    counts = []
    rounded = torch.zeros_like(value)
    for j, bits in enumerate(PRECISIONS, 1):
        m = choices == j
        counts.append(m.sum(1))
        data = put_rows(rows[m], bits)
        result.append(data)
        rounded[m] = get_rows(data, bits)[:, 1]
    summary = merge_tail(q, torch.cat(norms), a, right, suffix, y, rounded.float())
"""
        + joint[b:]
    )
    joint = joint.replace(
        "put_rows(last, 8)), None", "put_rows(last, 8), summary), None"
    )
    joint = joint.replace("data, last = wire", "data, last, (keys, values) = wire")
    joint = joint.replace(
        "    start = n - 1 - counts.sum(1)",
        """    summary = torch.stack((get_rows(keys, 4), get_rows(values, 8)), 2)
    rank = summary.size(1)
    start = n - 1 - rank - counts.sum(1)""",
    )
    joint = joint.replace(
        "    kv[:, -1] =",
        """    kv[:, -1-rank:-1] = summary
    kv[:, -1] =""",
    )
    return code.rstrip() + "\n\n\n" + joint + "\n\n" + (HERE / "merge.inc").read_text()
