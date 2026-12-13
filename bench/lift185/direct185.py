"""Actual byte-constrained continuation regression on development data."""

import sys

from ans185 import wire185
from panel176 import size
from pilot185 import trial
from pursuit185 import design, pursue
from shared185 import f
from smoke185 import setup


def cap(n, wire):
    return max(0, min(48, (1474560 * n // 1852 - size(wire) - 3072) // (288 * 74)))


def variants(obj, kit, kv, q, ids, rec, row):
    glob = obj.encode_packet.__globals__
    n = ids.numel()
    core = obj.inner_packet(row["packet"])
    wire = wire185(obj, core)
    count = cap(n, wire)
    if count < 3:
        # Development fallback for high entropy samples. Rebuild the sparse block.
        saved = obj.importance
        obj.importance = lambda *args: row["scores"].cuda()
        state = obj.prepare(kv, q, {"input_ids": ids})
        obj.importance = saved
        _, obs, full, tokens = glob["measure"](obj, kv, ids, True)
        core = obj.allocate(
            kv, *state, row["peaks"].cuda(), row["budget"], row["weight"], True
        )
        del state
        core = obj.finalize(kv, core, obs, row["weight"])
        wire = wire185(obj, core)
        count = cap(n, wire)
    else:
        _, obs, full, tokens = glob["measure"](obj, kv, ids, True)
    rec0 = obj.recover(core)
    goal = glob["local_logits"](obj.model, kv, tokens)

    def build(block):
        return glob["add_delta"]([(k, v.clone(), mask) for k, v, mask in rec0], block)

    def loss(block):
        cand = build(block)
        pred = glob["local_logits"](obj.model, cand, tokens)
        dist = (goal.exp() * (goal - pred)).sum(1)
        err = dist + 0.15 * (goal.argmax(1) != pred.argmax(1)).float()
        return (0.35 * err[:4].mean() + 0.65 * err.mean()).item()

    best = None
    val = loss(best)
    alt = None
    t = f.seconds()
    if count:
        for probe, ridge, decay in [
            (full, 5e-5, 0.5),
            (full, 1e-5, 1.5),
            (obs, 3e-4, 0.5),
            (obs, 4e-5, 2.0),
        ]:
            block = glob["continuation_fit"](rec0, probe, count, ridge, decay)
            cost = loss(block)
            if cost < val:
                best, val = block, cost
    yield (
        "capped",
        build(best),
        size((wire, best)),
        {"count": count, "loss": val, "time": f.seconds() - t},
    )
    t = f.seconds()
    if count:
        for label, ridge, decay in [
            ("omp", 0.00001, 0.55),
            ("early", 0.000002, 1.4),
            ("tight", 0.0000003, 0.15),
        ]:
            cand = pursue(
                design(rec0, full, count, decay), count, ridge, glob["encode_delta"]
            )
            cost = loss(cand)
            if cost < val:
                best, val = cand, cost
                alt = label
            yield label, build(cand), size((wire, cand)), {"count": count, "loss": cost}
    else:
        for label in ["omp", "early", "tight"]:
            yield label, rec0, size((wire, None)), {"count": count, "loss": val}
    yield (
        "joint",
        build(best),
        size((wire, best)),
        {
            "count": count,
            "loss": val,
            "time": f.seconds() - t,
            "omp": int(alt is not None),
        },
    )


if __name__ == "__main__":
    trial(sys.argv[1], sys.argv[2], int(sys.argv[3]), "direct", variants, setup)
