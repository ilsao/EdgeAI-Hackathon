"""Isolate repeated FP32 additions for the exact same delayed packet."""

import json

import torch
from fd import HERE, f, items, load, size
from make import SUB, digest
from trial176 import equal


def diff(a, b):
    for first, second in zip(a, b):
        assert equal(first[0], second[0]) and equal(first[2], second[2])
    return sum(int((first[1] != second[1]).sum()) for first, second in zip(a, b))


@torch.inference_mode()
def main():
    path = SUB / "focus188" / "compress.py"
    model, tok = load()
    obj = f.codec(path, 1, model, tok)
    dec = f.codec(path, 1, None, None)
    report = {"job": f.job, "code": digest(path), "tests": []}
    for tag, _i, ids in items("delay", 1):
        _, kv, q = f.prefill(model, ids, 32)
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": ids.numel()})
        assert not packet[2]
        del kv, q
        a = dec.decompress(packet)
        core = dec.inner_packet(packet)
        b = dec.recover(core)
        result = {
            "tag": tag,
            "n": ids.numel(),
            "bytes": size(packet),
            "different_v": [],
        }
        for _ in range(3):
            assert equal(b, dec.recover(core))
            result["different_v"].append(diff(a, dec.decompress(packet)))
        report["tests"].append(result)
        print(result)
        del a, b, packet
    (HERE / "results" / ("repeat-" + f.job + ".json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
