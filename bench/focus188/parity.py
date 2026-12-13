"""Compare the portable codec with standalone development calculations."""

import json

import torch
from fd import HERE, codec, f, items, load, predecessor, scores_row, size
from full import variants
from make import SUB, digest
from trial176 import equal


@torch.inference_mode()
def run():
    name = "focus188"
    lock = json.loads((HERE / (name + ".json")).read_bytes())
    assert all(digest(SUB / name / k) == v for k, v in lock.items())
    cfg = json.loads((HERE / "selection.json").read_bytes())
    model, tok = load()
    path = SUB / name / "compress.py"
    enc = f.codec(path, 1, model, tok)
    dec = f.codec(path, 1, None, None)
    old = predecessor(model, tok)
    ref = codec(model, tok)
    checks = []
    for tag, i, ids in list(items("delay", 1)) + list(items("direct", 2)):
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, 32)
        row = scores_row(tag, i, ids)
        info = {"input_ids": ids, "context_length": n}
        packet = enc.compress(kv, q, info)
        if tag == "prompt":
            other = f.codec(path, 1, model, tok)
            other.importance = lambda *_, row=row: row["scores"].cuda()
            baseline = other.compress(kv, q, info)
            assert equal(packet, baseline)
            expected = other.decompress(baseline)
            del other
        else:
            assert not packet[2]
            for k, expected, _b, _ in variants(old, ref, kv, q, ids, row):
                if k == cfg["delayed"]:
                    break
                del expected
            assert k == cfg["delayed"]
        del kv, q
        output = dec.decompress(packet)
        check = {
            "tag": tag,
            "n": n,
            "direct": packet[2],
            "ratio": n * 147456 / size(packet),
            "equal": equal(expected, output),
        }
        if not check["equal"]:
            check["different_elements"] = sum(
                int((a != b).sum())
                for u, v in zip(expected, output)
                for a, b in zip(u, v)
            )
        checks.append(check)
        print(check)
        del output, expected, packet
        assert not f.hooks(model)
    (HERE / "results/parity.json").write_text(
        json.dumps({"job": f.job, "lock": lock, "cases": checks}, indent=2) + "\n"
    )
    assert len(checks) == 4 and all(r["equal"] for r in checks)


if __name__ == "__main__":
    run()
