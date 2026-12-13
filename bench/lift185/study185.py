"""Evaluate packet-budgeted pairs of residual vectors on the shared dev panel."""

import sys

from ans185 import wire185
from pair176 import pair_apply, pair_delta, pair_scores
from panel176 import size
from pilot185 import trial
from probes import queries
from smoke185 import setup


def fallback_weight(n, wire):
    return max(0, min(40, (1474560 * n // 1852 - size(wire) - 3072) // (288 * 74)))


def pair_options(rec, kv, probe):
    err, peak, vd = pair_scores(rec, kv, probe)
    return {
        "error": err,
        "peak": peak,
        "joint": peak * err,
        "diverse": err / err.square().mean(-1, True).clamp_min(1e-12).pow(0.35),
        "value": vd,
        "balanced": err / err.mean(-1, True).clamp_min(1e-8).sqrt(),
    }


def variants(obj, kit, kv, q, ids, rec, row):
    data = obj.inner_packet(row["packet"])
    wire = wire185(obj, data)
    n = ids.numel()
    count = fallback_weight(n, wire)
    if count < 3:
        from budget185 import alt, context

        data, _, _ = alt(obj, kv, ids, row, context(obj, kv, q, ids, row), 16, -46 * n)
        rec = obj.recover(data)
        wire = wire185(obj, data)
        count = fallback_weight(n, wire)
    assert count > 0
    options = pair_options(rec, kv, queries(obj, kv, ids))
    for name, score in options.items():
        block = pair_delta(rec, kv, score, count)
        cost = size((wire, block, False))
        assert cost * 1851 <= 1474560 * n
        out = pair_apply([(k.clone(), v.clone(), m) for k, v, m in rec], block, 1.0)
        yield name, out, cost, {"count": count}
        del out


if __name__ == "__main__":
    trial(sys.argv[1], sys.argv[2], int(sys.argv[3]), "delay", variants, setup)
