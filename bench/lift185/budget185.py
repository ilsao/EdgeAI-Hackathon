"""Compute matched KV-allocation variants from saved replay scores on fixed dev inputs."""

import io
import sys
import zlib

import torch
from ans185 import wire185
from panel176 import size
from pilot185 import trial
from probe185 import groups
from shared185 import f, folder
from smoke185 import setup
from train185 import adapt


def rotary(x, positions, inverse=False):
    freq = positions.float()[:, None] * 1000000 ** (
        -torch.arange(0, 128, 2, device=x.device) / 128
    )
    co, si = freq.cos(), freq.sin()
    if inverse:
        si = -si
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * co - b * si, b * co + a * si), -1)


def allocate(
    self, kv, scores, side, residual, stats, budget, weight, tight, bonus, priority
):
    n = scores.size(-1)
    limit = (
        (147456 * n) * 10 // (1920 if tight else 1752) - 1024 + (0 if tight else bonus)
    )
    # More high precision rows for prompts with many strong probe contributions.
    count = max(1, int(n * budget / 148))
    picked, extra = self.detail(kv, stats.clone(), count)
    # Reinvest some of the savings from compressing the mask and gains.
    # The archive-size check below is authoritative.
    offset_cost = 36 * 8 * (128 + 2) + 1024
    rows = (
        limit
        - 136 * n
        - 288 * 2080
        - (36 - self.reclaimed) * n
        - 148 * count
        - 8192
        - offset_cost
    ) // 15
    # Favor positions that have both high replay importance and high
    # prediction error in the calibrated key/value projection space.
    rank = self.select(scores, priority + 0.1 * weight)
    pos = torch.arange(n, device=stats.device)
    for i, (k, v) in enumerate(residual):
        r = (
            torch.cat((rotary(k[0], pos, True), v[0].float()))
            - self.params["mean"][i, :, None].float()
        )
        err = (r @ self.params["basis"][i].float()).norm(dim=-1)
        z = err / err[:, 4:-4].mean(-1, True).clamp_min(1e-6)
        rank[i] *= z.reshape(2, 8, n).mean(0).clamp(0.25, 4.0).pow(0.35 + 0.65 * weight)
    rank[:, :, :4] = rank[:, :, -4:] = -1
    rank.view(-1)[picked] = -1
    while True:
        counts, edge, step, mask, kc, vc, kg, vg = self.pack(residual, rank, rows)

        def shrink(g):
            return (10 * (g.float() / 88).log2()).round().clamp(0, 15).byte()

        gains = 16 * shrink(kg) + shrink(vg)
        packed = torch.frombuffer(
            bytearray(zlib.compress(gains.numpy(), 1)), dtype=torch.uint8
        )
        payload = (((counts, edge, step, mask, kc, vc, packed), side), extra)
        buf = io.BytesIO()
        torch.save(payload, buf)
        if buf.tell() + offset_cost <= limit:
            return payload
        rows -= max(128, (buf.tell() + offset_cost - limit + 12) // 13)
        if rows < 1:
            raise ValueError("packet budget")


def context(obj, kv, queries, ids, row):
    saved = obj.importance
    obj.importance = lambda *args: row["scores"].cuda()
    try:
        state = obj.prepare(kv, queries, {"input_ids": ids})
    finally:
        obj.importance = saved
    obs = (
        obj.encode_packet.__globals__["measure"](obj, kv, ids, False)[1]
        if row["weight"] > 0
        else None
    )
    return state, obs


def alt(obj, kv, ids, row, cached, base, bonus, priority=0.5):
    glob = obj.encode_packet.__globals__
    state, obs = cached
    n = ids.numel()
    weight = row["weight"]
    elevated = base + (96 - base) * weight
    tight = False
    for tight in (False, True):
        core = allocate(
            obj,
            kv,
            *state,
            row["peaks"].cuda(),
            elevated,
            weight,
            tight,
            bonus,
            priority,
        )
        payload = obj.finalize(kv, core, obs, weight)
        if weight < 0.5:
            codes = glob["normalized"](obj, payload[0][0][1])
            dz = glob["directions"](obj, kv, obj.recover(payload), state[0])
            payload = glob["replace"](payload, glob["lloyd"](codes + 0.35 * dz))
        wire = wire185(obj, payload)
        if size(wire) + 3072 <= 1474560 * n // 1852:
            break
    cost = size((wire, None, False))
    assert 1474560 * n >= 1851 * cost
    return payload, cost, int(tight)


def variants(obj, kit, kv, q, ids, rec, row):
    cached = context(obj, kv, q, ids, row)
    bonus = min(40 * ids.numel(), 155000)
    for name, base, extra, priority in [
        ("more_pq", 16, bonus, 0.5),
        ("detail", 35, bonus, 0.5),
        ("sparse", 5, bonus, 0.5),
        ("detail_max", 58, bonus, 0.5),
        ("shallow", 16, bonus, 0.4),
        ("flat", 16, bonus, 0.6),
    ]:
        t = f.seconds()
        payload, cost, tight = alt(obj, kv, ids, row, cached, base, extra, priority)
        rec2 = obj.recover(payload)
        yield name, rec2, cost, {"tight": tight, "seconds": f.seconds() - t}
        del payload, rec2


def teacher_variants(obj, kit, kv, q, ids, rec, row):
    glob = obj.encode_packet.__globals__
    mask = groups(obj.inner_packet(row["packet"]))
    scales = glob["stats"](rec)
    packet = obj.inner_packet(row["packet"])
    cost = size((wire185(obj, packet), None, False))
    for name, epoch, gain in [
        ("e1", 0, 1.0),
        ("e2", 1, 1.0),
        ("e4", 3, 1.0),
        ("boost", 3, 2.0),
        ("small", 3, 0.5),
        ("strong", 1, 1.5),
    ]:
        yield name, adapt(rec, mask, kit[epoch] * gain, scales), cost, {}


def weights(obj):
    setup(obj)
    return torch.load(folder("1024266") / "adapter.pt", weights_only=True).cuda()


if __name__ == "__main__":
    choice = sys.argv[2]
    variants0, init = (
        (teacher_variants, weights) if choice == "teacher" else (variants, setup)
    )
    trial(sys.argv[1], choice, int(sys.argv[3]), "delay", variants0, init)
