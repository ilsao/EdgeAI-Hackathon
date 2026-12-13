"""Estimate extra savings from conditioning PQ symbols on more than one prior row."""

import json
import zlib
from pathlib import Path

import numpy as np
import splits
import torch
from fd import f, items, predecessor, scores_row
from shared185 import OLD

HERE = Path(__file__).resolve().parent


def neighbors(side, bits):
    # Nearest earlier positions in the same head among the 64 closest latents.
    # Round in FP64 then use integer-valued dot products and an explicit tie break.
    code, step = side
    n = len(code)
    x = code.cuda()
    x = (
        torch.stack([x % 16, x // 16], -1).flatten(1).double() - 7
    ) * step.cuda().repeat_interleave(64, 1).double()
    x = (
        (x * (384 / x.norm(dim=1, keepdim=True).clamp_min(1.0e-5)))
        .round()
        .clamp(-120, 120)
        .float()
    )
    idx = torch.arange(n, device=x.device, dtype=torch.long)
    order = []
    for j in range(0, n, 512):
        y = x[j : j + 512] @ x.T
        y.masked_fill_(idx[None, :] >= idx[j : j + 512, None], -200000)
        order.append(((y.long() << 16) + idx).topk(64, dim=1).values)
    order = torch.cat(order, 0)
    scores = order >> 16
    positions = order & 65535
    mask = (
        torch.from_numpy(
            np.unpackbits(np.frombuffer(zlib.decompress(bits.numpy()), np.uint8))
        )
        .cuda()
        .reshape(288, n)
    )
    loc = mask.flatten().cumsum(0, dtype=torch.int32).view_as(mask) * mask
    row, col = mask.nonzero(as_tuple=True)
    ids = loc[row[:, None], positions[col]]
    score = scores[col].masked_fill(ids == 0, -200001)
    pick = torch.where(score >= 0, 64 - torch.arange(64, device=ids.device), 0)
    vals, hits = pick.topk(8, dim=1)
    near = ids.gather(1, hits).long() - 1
    sim = score.gather(1, hits)
    cls = torch.where(
        vals > 0, (row[:, None] // 48) * 12 + sim.clamp(0, 147455) // 12288, 72
    )
    return near, cls, row


def savings(obj, data):
    (fields, side), _ = data[0]
    _, _, _, mask, k, v, _g = fields
    parent, cls, row = neighbors(side, mask)
    sym = torch.cat((k, v), 1).long().cuda()
    chan = torch.arange(14, device=sym.device)[None]
    entry = obj.params["enc"].view(288, 15, 256)[row[:, None], chan, sym]
    bits = 12.0 - (entry >> 12).double().log2()
    pending = torch.ones_like(sym, dtype=torch.bool)
    kvm = (chan >= 8).long()
    result = []
    for j in range(8):
        idx = cls[:, j, None] * 2 + kvm
        valid = cls[:, j, None] < 72
        same = (sym == sym[parent[:, j]]) & valid & pending

        def by(x, idx=idx):
            return torch.bincount(
                idx.flatten(), weights=x.flatten().double(), minlength=146
            )

        hit = by(same)
        total = by(pending & valid)
        raw = by(bits * same)
        pr = hit / total.clamp_min(1)
        delta = (
            raw
            + hit * pr.clamp_min(1.0e-8).log2()
            + (total - hit) * (1 - pr).clamp_min(1.0e-8).log2()
        )
        yes = (delta > 4) & (total > 64) & (pr > 0.0195)
        used = same & yes[idx]
        result.append(
            {
                "rank": j + 1,
                "copied": int(used.sum()),
                "bytes": float(delta[yes].sum() / 8),
                "active": int(yes.sum()),
            }
        )
        pending &= ~used
    return result


@torch.inference_mode()
def main():
    splits.configure("dev")
    splits.prepare("dev")
    obj = f.codec(OLD.parent / "key196/compress.py", 1, None, None)
    old = predecessor(None, None)
    cases = []
    for tag, i, ids in list(items("delay", 4)) + list(items("direct", 4)):
        data = old.inner_packet(scores_row(tag, i, ids)["packet"])
        rows = savings(obj, data)
        cases.append({"tag": tag, "n": ids.numel(), "estimates": rows})
        print(tag, ids.numel(), [round(q["bytes"]) for q in rows])
    totals = [sum(case["estimates"][j]["bytes"] for case in cases) for j in range(8)]
    print(totals)
    (HERE / "results/forest.json").write_text(
        json.dumps({"job": f.job, "bytes": totals, "cases": cases}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
