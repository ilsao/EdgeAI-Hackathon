"""Measure redundancy of repeated PQ symbols using only decoder-visible quantities."""

import json
import zlib
from pathlib import Path

import numpy as np
import splits
import torch
from fd import f, items, predecessor, scores_row


def neighbors(side, bits, previous=False):
    # Integer dot products are exactly representable in FP32 (also using TF32).
    code, step = side
    n = len(code)
    x = code.cuda()
    x = (
        torch.stack([x % 16, x // 16], -1).flatten(1).float() - 7
    ) * step.cuda().repeat_interleave(64, 1)
    if previous:
        x = torch.cat([x[:, :192], x.roll(1, 0)[:, :64]], 1)
    x = (
        (x * (384 / x.norm(dim=1, keepdim=True).clamp_min(1.0e-5)))
        .round()
        .clamp(-120, 120)
    )
    idx = torch.arange(n, device=x.device)
    score = []
    for j in range(0, n, 1024):
        y = x[j : j + 1024] @ x.T
        y.masked_fill_(idx[None, :] >= idx[j : j + 1024, None], -200000)
        score.append(y.topk(64, dim=1))
    order = torch.cat([s.indices for s in score], 0)
    gains = torch.cat([s.values for s in score], 0)
    mask = (
        torch.from_numpy(
            np.unpackbits(np.frombuffer(zlib.decompress(bits.numpy()), np.uint8))
        )
        .cuda()
        .reshape(288, n)
    )
    loc = mask.flatten().cumsum(0, dtype=torch.int32).view_as(mask) * mask
    row, col = mask.nonzero(as_tuple=True)
    ids = loc[row[:, None], order[col]]
    hit = (ids > 0).int().argmax(1)
    ptr = ids.gather(1, hit[:, None]).flatten().long() - 1
    gain = gains[col, hit]
    ptr[ptr >= torch.arange(len(ptr), device=x.device)] = -1
    return row, ptr, gain


def probe(obj, data, prev):
    (fields, side), _detail = data[0]
    _counts, _, _, mask, k, v, amp = fields
    gain = torch.frombuffer(bytearray(zlib.decompress(amp.numpy())), dtype=torch.uint8)
    symbols = torch.cat([k, v, gain[:, None]], 1).cuda().long()
    rows, idx, sim = neighbors(side, mask, prev)
    ok = (idx >= 0) & (sim >= 0)
    copied = (symbols == symbols[idx]) & ok[:, None]
    freq = obj.params["enc"].reshape(288, 15, 256)
    channel = torch.arange(15, device=sim.device)[None]
    cost = 12 - (freq[rows[:, None], channel, symbols] >> 12).float().log2()
    # Equal edge lengths, token-independent categories.
    kind = rows // 48
    quality = (sim / 147456 * 12).clamp(0, 11).long()
    cls = (
        (kind * 12 + quality)[:, None] * 3
        + (channel >= 8).long()
        + (channel >= 14).long()
    )

    def sumby(x):
        return torch.bincount(
            cls.flatten(), weights=x.flatten().double(), minlength=216
        ).view(6, 12, 3)

    hit = sumby(copied)
    total = sumby(ok[:, None].expand_as(copied))
    saving = sumby(cost * copied)
    p = hit / total.clamp_min(1)
    cost = hit * (-torch.log2(p.clamp_min(1.0e-8))) + (total - hit) * (
        -torch.log2((1 - p).clamp_min(1.0e-8))
    )
    return {
        "symbols": total.sum().item(),
        "copy": (hit.sum() / total.sum()).item(),
        "savings": ((saving - cost).clamp_min(0).sum() / 8).item(),
        "raw": ((saving - cost).sum() / 8).item(),
        "parts": ((saving - cost).clamp_min(0).sum((0, 1)) / 8).tolist(),
        "match_bins": (hit.sum((0, 2)) / total.sum((0, 2)).clamp_min(1)).tolist(),
    }


@torch.inference_mode()
def main():
    splits.configure("dev")
    splits.prepare("dev")
    src = f.ROOT / "highrate/submissions/replay195/compress.py"
    obj = f.codec(src, 1, None, None)
    old = predecessor(None, None)
    out = []
    for tag, i, ids in list(items("delay", 4)) + list(items("direct", 4)):
        row = scores_row(tag, i, ids)
        data = old.inner_packet(row["packet"])
        rec = {"tag": tag, "n": ids.numel()}
        for name, prev in [("current", False), ("pair", True)]:
            rec[name] = probe(obj, data, prev)
        out.append(rec)
        print(tag, ids.numel(), rec["current"]["savings"], rec["pair"]["savings"])
    (Path(__file__).parent / "results/neighbor.json").write_text(
        json.dumps({"job": f.job, "cases": out}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
