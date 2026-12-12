"""Profile packet cost and quantization sensitivity on development prefixes."""

import json
import sys
import zlib

import numpy as np
import torch
from panel176 import (
    HERE,
    control,
    f,
    finish,
    grade,
    items,
    labels,
    load,
    read,
    size,
    summarize,
)


def profile(packet):
    (((_, e, _s, mask, k, v, g), (codes, step)), (idx, detail, scale)), _offset = packet

    def z(x):
        return len(zlib.compress(x.numpy().tobytes(), 2))

    def entropy(x):
        a = np.bincount(x.numpy().view(np.uint8).ravel()).astype(float)
        p = a[a > 0] / a.sum()
        return round(-len(x.flatten()) * (p * np.log2(p)).sum() / 8)

    def byplane(x):
        return len(
            zlib.compress(
                np.packbits(
                    np.unpackbits(x.numpy().view(np.uint8).reshape(-1, 1), axis=1).T
                ).tobytes(),
                2,
            )
        )

    def delta(x):
        return torch.from_numpy(np.diff(x.numpy(), prepend=0).astype(np.int16))

    return {
        "total": size(packet),
        "edge": e.nbytes,
        "edgeZip": z(e),
        "edgeBits": byplane(e),
        "edgeEntropy": entropy(e),
        "mask": mask.nbytes,
        "kg": g.nbytes,
        "pq": k.nbytes + v.nbytes,
        "pqZip": z(k.T) + z(v.T),
        "pqEnt": entropy(k) + entropy(v),
        "codes": codes.nbytes,
        "codeZip": z(codes),
        "codePlane": byplane(codes),
        "codeEnt": entropy(codes),
        "detail": detail.nbytes,
        "detailEnt": entropy(detail),
        "detailSteps": scale.nbytes,
        "steps": step.nbytes,
        "idx": idx.nbytes,
        "delta": z(delta(idx)),
    }


def quantize(data, bits):
    code, step = data
    m = 2 ** (bits - 1) - 1
    x = code.float() * step
    s = (x.abs().amax(-1, True).clamp_min(1e-5) / m).half()
    return (x / s).round().clamp(-m, m).to(torch.int8), s


def variants(packet):
    yield "project175", packet
    (((counts, e, s, *rest), side), extra), offset = packet
    for bits in (7, 6, 5, 4):
        q, b = quantize((e, s), bits)
        yield f"edge{bits}", ((((counts, q, b, *rest), side), extra), offset)


@torch.inference_mode()
def run():
    model, tok = load()
    obj = control(model, tok)
    rows = []
    for mode, ix, ids in items("delay", 4):
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, 32)
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
        cost = profile(packet)
        gold = labels(model, tok, mode, ix, kv, ids)
        obs = {}
        sizes = {}
        if mode == "race":
            obs["bf16"] = grade(model, tok, mode, kv, gold)
        for method, trial in variants(packet):
            rec = obj.decompress(trial)
            obs[method] = grade(model, tok, mode, rec, gold)
            sizes[method] = size(trial)
            del rec
        del kv, q
        rows.append(
            {"mode": mode, "ix": ix, "n": n, "cost": cost, "size": sizes, "scores": obs}
        )
        print(mode, ix, n, cost["total"])
    finish(rows)


def report(job):
    rows = read(job)
    summarize(rows, job)
    usage = {
        k: sum(r["cost"][k] for r in rows) / sum(r["n"] for r in rows)
        for k in rows[0]["cost"]
    }
    print(usage)
    (HERE / "results" / "cost.json").write_text(json.dumps(usage, indent=2) + "\n")


if __name__ == "__main__":
    report(sys.argv[2]) if sys.argv[1] == "report" else run()
