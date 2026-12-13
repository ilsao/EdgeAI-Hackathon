"""Calibration panels for extra KV residuals. No answers are loaded or scored here."""

import json
import sys
from itertools import islice
from pathlib import Path

import torch
from compact import flatten_fields
from diagnostic import diagnose
from displace import refresh
from fd import f, size
from mc import logits
from narrative import examples, read
from neighbors import held_queries
from shared185 import OLD
from thermal_dev import groups

HERE = Path(__file__).resolve().parent
KIND = ("spectrum", "consistent", "light", "value", "dual", "binary")


def loc(job, stage, i):
    p = f.WORK / "residual202" / str(job) / stage
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{i}.json"


def panel(tok):
    for _, prefix, meta in islice(examples(tok), 2):
        yield "long", prefix, [s for _, _, s in meta[:5]]
    # Use the same prefix and suffix-only example generator as the original
    # cross-layer pilot, with two additional calibration mixtures per shard.
    from training import examples as mixed

    for prefix, suffixes in islice(mixed(tok, f.shard, 2, seed=391187), 2):
        yield "mixed", prefix, suffixes


@torch.inference_mode()
def run():
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = f.codec(OLD.parent / "refine198/compress.py", 1, model, tok)
    out = []
    for tag, prefix, questions in panel(tok):
        torch.cuda.reset_peak_memory_stats()
        start = f.seconds()
        ids = torch.tensor([prefix], device="cuda")
        n = len(prefix)
        _, kv, q = f.prefill(model, ids, 32)
        meta = {"input_ids": ids, "context_length": n}
        orig = obj.importance
        local = orig(kv, q, meta)
        obj.importance = lambda *args, local=local: local
        try:
            packet = obj.compress(kv, q, meta)
        finally:
            obj.importance = orig
        assert not packet[2] and packet[1] is not None
        data = obj.inner_packet(packet)
        mask = groups(data)
        result = {"n": n, "tag": tag, "views": {}}
        signals = None
        ref = None
        g = obj.finalize.__globals__
        base = g["apply"](obj.recover(data), packet[1], 1.0)
        cur = obj.decompress(packet)
        begin = f.seconds()
        # Finish the optional encoder paths before any held-out query is seen.
        results = [("spectrum", base, size(flatten_fields(packet)), {})] + list(
            refresh(obj, kv, cur, local, data, packet, KIND[1:])
        )
        result["refresh"] = f.seconds() - begin
        for kind, recon, cost, info in results:
            if kind == "spectrum":
                ref = recon
                # Only after compression and the estimate of all corrections.
                signals = held_queries(obj, kv, ids, questions)
                teacher = torch.stack([logits(model, kv, s, [0])[0] for s in questions])
            if kind == "consistent":
                assert all(
                    torch.equal(a, b)
                    for x, y in zip(recon, obj.decompress(packet))
                    for a, b in zip(x, y)
                )
            m = diagnose(obj, kv, ref, recon, mask, signals)
            got = torch.stack([logits(model, recon, s, [0])[0] for s in questions])
            m += [
                float((teacher.exp() * (teacher - got)).sum()),
                int((teacher.argmax(1) == got.argmax(1)).sum()),
            ]
            result["views"][kind] = dict(info, cost=cost, m=m)
            del recon
        result["peak"] = torch.cuda.max_memory_allocated() / 2**30
        print(
            tag, n, round(f.seconds() - start, 2), round(result["peak"], 2), flush=True
        )
        out.append(result)
        assert not f.hooks(model)
        del signals, ref, kv, q, mask, data, packet, results, cur, base, local
    loc(f.job, "projection", f.shard).write_text(json.dumps(out, allow_nan=False))


def report(job):
    data = [r for i in range(16) for r in read(loc(job, "projection", i))]
    assert len(data) == 64
    result = {
        "job": job,
        "peak": max(r["peak"] for r in data),
        "refresh_four_max": max(r["refresh"] for r in data),
        "panels": {},
    }
    for tag in ("long", "mixed"):
        rows = [r for r in data if r["tag"] == tag]
        assert len(rows) == 32
        panel = {}
        for name in KIND:
            a = [r["views"][name] for r in rows]
            x = torch.tensor([r["m"] for r in a], dtype=torch.float64).sum(0)
            if name == "spectrum":
                ref = x
            pp = (100 * (x[2:8] / ref[2:8] - 1)).tolist()
            res = {
                "ratio": sum(147456 * r["n"] for r in rows) / sum(t["cost"] for t in a),
                "kl": float(x[8]) / 160,
                "match": int(x[9]),
                "corrected": sum(r.get("fits", 0) for r in a),
            }
            res.update(
                dict(
                    zip(
                        (
                            "key",
                            "value",
                            "key_read",
                            "value_read",
                            "attention_kl",
                            "output",
                        ),
                        pp,
                        strict=True,
                    )
                )
            )
            if name not in ("spectrum", "consistent"):
                res.update(
                    rows_per_token=sum(t["changed"] for t in a) / len(a),
                    extra_bytes=sum(t["bytes"] for t in a) / len(a),
                )
            panel[name] = res
        result["panels"][tag] = panel
        print(tag, panel)
    (HERE / "results/projection.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        run()
    else:
        report(sys.argv[2])
