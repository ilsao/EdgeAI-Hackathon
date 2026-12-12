"""Test candidate on all frozen RACE train development packs under both boundaries."""

import io
import json
import sys
from pathlib import Path

import torch
from build import sha
from continuation import complete_batched
from dev import f
from mc import DATA

HERE = Path(__file__).resolve().parent


def check(name):
    folder = f.ROOT / "highrate/submissions" / name
    lock = json.loads((HERE / (name + ".json")).read_bytes())
    assert all(sha(folder / k) == h for k, h in lock.items())
    return folder, lock


def answer(model, tok, layers, mode, n, s, gold):
    if mode == "prompt":
        layers = [tuple(t[:, :, :-1] for t in part) for part in layers]
        n -= 1
        s = s[-1:]
    ids = torch.nn.functional.pad(torch.tensor([s], device="cuda"), (n, 0))
    value = complete_batched(model, tok, layers, ids, n, 8).strip().upper()
    return [int(value == gold), int(value not in ("A", "B", "C", "D"))]


@torch.inference_mode()
def run(name, count):
    folder, lock = check(name)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    o = f.codec(folder / "compress.py", 1, model, tok)
    dec = f.codec(folder / "compress.py", 1, None, None)
    records = []
    for ix in range(f.shard, 16 * count, 16):
        p = torch.load(DATA / f"prefix{ix}.pt", weights_only=True)
        for mode in ("delayed", "prompt"):
            if mode == "prompt":
                qs = torch.load(DATA / f"dev{ix}.pt", weights_only=True)[:1]
                ids = torch.cat([p, torch.tensor(qs[0][0])])[None].cuda()
            else:
                ids = p[None].cuda()
            n = ids.numel()
            start = f.seconds()
            _, kv, q = f.prefill(model, ids, 32)
            pkt = o.compress(kv, q, {"input_ids": ids, "context_length": n})
            buf = io.BytesIO()
            torch.save(pkt, buf)
            elapsed = f.seconds() - start
            size = buf.tell()
            assert 175 * size <= n * 147456
            buf.seek(0)
            t = f.seconds()
            restored = dec.decompress(
                torch.load(buf, map_location="cpu", weights_only=True)
            )
            dur = f.seconds() - t
            if mode == "delayed":
                qs = torch.load(DATA / f"dev{ix}.pt", weights_only=True)
            base = [answer(model, tok, kv, mode, n, s, gold) for s, gold in qs]
            candidate = [
                answer(model, tok, restored, mode, n, s, gold) for s, gold in qs
            ]
            records.append(
                {
                    "ix": ix,
                    "mode": mode,
                    "base": base,
                    "candidate": candidate,
                    "n": n,
                    "size": size,
                    "enc": elapsed,
                    "restore": dur,
                }
            )
            assert not f.hooks(model)
            print("dev", mode, ix, n, round(elapsed, 3), round(dur, 3))
            del kv, q, pkt, restored
    out = DATA / f.job
    out.mkdir(exist_ok=True)
    (out / f"{f.shard}.json").write_text(json.dumps({"rows": records, "lock": lock}))


def report(job):
    data = [json.loads((DATA / job / f"{i}.json").read_bytes()) for i in range(16)]
    lock = data[0]["lock"]
    assert all(d["lock"] == lock for d in data)
    result = {"job": job, "lock": lock}
    for mode in ("delayed", "prompt"):
        rows = [r for d in data for r in d["rows"] if r["mode"] == mode]
        b = torch.tensor([r["base"] for r in rows])
        a = torch.tensor([r["candidate"] for r in rows])
        result[mode] = {
            "n": b[:, :, 0].numel(),
            "bf16": int(b[:, :, 0].sum()),
            "candidate": int(a[:, :, 0].sum()),
            "invalid": int(a[:, :, 1].sum()),
            "performance": float(100 * a[:, :, 0].sum() / b[:, :, 0].sum()),
            "ratio": 147456 * sum(r["n"] for r in rows) / sum(r["size"] for r in rows),
            "minimum": min(147456 * r["n"] / r["size"] for r in rows),
            "restore": sum(r["restore"] for r in rows) / len(rows),
        }
        print(mode, result[mode])
    (HERE / "results" / f"{job}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        run(sys.argv[1], int(sys.argv[2]))
