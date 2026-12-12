"""Variants for tuning on the two development sets. No validation paths."""

import io
import types
import zlib

import probes
import torch
from dev import f
from mathops import rotary


def configure(obj):
    method = obj.allocate
    obj.allocate = types.MethodType(allocate, obj)
    return method


def run(obj, kv, q, ids, version):
    info = {"input_ids": ids, "context_length": ids.numel()}
    orig = configure(obj)
    obs = probes.teacher(kv, probes.queries(obj, kv, ids))
    peak = torch.stack([x[-1] for x in obs])
    stats = obj.probe(kv, ids)
    base, side, res = obj.prepare(kv, q, info)
    rms = torch.stack([x[-2] for x in obs])
    rms = rms / rms.mean((1, 2), True).clamp_min(1e-9)
    if version == "budget":
        variants = {
            "none": (peak, 0, 1, 0.6),
            "plain": (peak, 0, 0, 0.6),
            "half": (peak, 0, 0.5, 0.6),
            "tiny": (peak, 8, 1, 0.6),
            "small": (peak, 20, 1, 0.6),
            "weak": (peak, 32, 1, 0.6),
            "scout": (stats, 20, 1, 0.6),
            "center": (peak, 16, 1, 0.85),
            "power": (peak, 16, 1, 0.4),
            "blend": (peak, 16, 1, 0.6),
        }
        old = f.codec(
            f.ROOT / "highrate/submissions/final/compress.py", 1, obj.model, obj.tok
        )
        old.importance = lambda *args: base
        yield "final", old.decompress(old.compress(kv, q, info))
        del old
        yield (
            "control",
            obj.decompress(obj.finalize(kv, orig(kv, base, side, res, stats))),
        )
        for key, (importance, obj.budget, obj.error, obj.priority) in variants.items():
            scores = base if key != "blend" else base * rms.clamp(0.1, 10).pow(0.15)
            core = obj.allocate(kv, scores, side, res, importance)
            payload = obj.finalize(kv, core)
            yield key, obj.decompress(payload)
            if key in ("none", "plain", "small", "weak"):
                obj.recenter = 0
                yield key + "_raw", obj.decompress(payload)
                obj.recenter = 0.5
    else:
        raise ValueError(version)
    obj.priority = 0.6
    obj.allocate = orig


def allocate(self, kv, scores, side, residual, stats):
    n = scores.size(-1)
    limit = (147456 * n) // 175 - 1024
    # More high precision rows for prompts with many strong probe contributions.
    count = max(1, int(n * self.budget / 148))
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
    rank = self.select(scores)
    pos = torch.arange(n, device=stats.device)
    for i, (k, v) in enumerate(residual):
        r = (
            torch.cat((rotary(k[0], pos, True), v[0].float()))
            - self.params["mean"][i, :, None].float()
        )
        err = (r @ self.params["basis"][i].float()).norm(dim=-1)
        z = err / err[:, 4:-4].mean(-1, True).clamp_min(1e-6)
        rank[i] *= z.reshape(2, 8, n).mean(0).clamp(0.25, 4.0).pow(self.error)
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
