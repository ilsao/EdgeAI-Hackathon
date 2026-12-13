"""Compare the portable codec with standalone development calculations."""

import json

import torch
from augment import variants as augmented
from bridge import variants as paired
from cascade import install
from fd import codec, f, items, load, predecessor, scores_row, size
from make import HERE, SUB, digest
from trial176 import equal


@torch.inference_mode()
def run():
    name = "sentry192"
    lock = json.loads((HERE / (name + ".json")).read_bytes())
    assert all(digest(SUB / name / k) == v for k, v in lock.items())
    cfg = json.loads((HERE / "selection.json").read_bytes())
    variants = augmented if cfg["delayed"] == "equal" else paired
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
            other = f.codec(SUB / "focus188/compress.py", 1, model, tok)
            install(other)
            other.importance = lambda *_, row=row: row["scores"].cuda()
            baseline = other.compress(kv, q, info)
            assert equal(enc.inner_packet(packet), other.inner_packet(baseline))
            assert equal(packet[1:], baseline[1:])
            expected = other.decompress(baseline)
            del other
        else:
            assert not packet[2]
            for k, expected, _b in variants(old, ref, kv, q, ids, row):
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
