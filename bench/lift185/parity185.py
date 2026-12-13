"""Compare the selected packed development algorithm against the frozen submission."""

import json

import torch
from build import sha
from full185 import direct, run_delay
from panel176 import items, load, size
from pilot185 import prepared
from refine185 import feedback, setup
from shared185 import HERE, OLD, f, predecessor, write
from trial176 import equal


@torch.inference_mode()
def main():
    model, tok = load()
    old = predecessor(model, tok)
    kit = setup(old)
    kit.finalize.__globals__["pursue"] = lambda state, n, r, encode: feedback(
        state, n, r
    )
    src = OLD.parent / "lift185"
    lock = json.loads((HERE / "lift185.json").read_bytes())
    assert all(sha(src / k) == v for k, v in lock.items())
    selection = json.loads((HERE / "selection.json").read_bytes())
    chosen = selection["config"]["delayed"]
    codec = f.codec(src / "compress.py", 1, model, tok)
    decoder = f.codec(src / "compress.py", 1, None, None)
    checks = []
    batch = list(items("delay", 1)) + list(items("direct", 2))
    assert len(batch) == 4
    for tag, ix, ids in batch:
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, 32)
        row = prepared("1024266", tag, ix, ids)
        packet = codec.compress(kv, q, {"input_ids": ids, "context_length": n})
        if tag == "prompt" or row["weight"] >= 0.5:
            expected, ref = direct(kit, kv, q, ids, row)
        else:
            for label, expected, ref in run_delay(old, kit, kv, q, ids, row):
                if label == chosen:
                    break
            assert label == chosen
        del kv, q
        restored = decoder.decompress(packet)
        check = {
            "mode": tag,
            "ix": ix,
            "n": n,
            "direct": packet[2],
            "ratio": n * 147456 / size(packet),
            "wire": equal(packet, ref),
            "equal": equal(restored, expected),
        }
        print(check)
        checks.append(check)
        assert not f.hooks(model)
        del expected, ref, packet, restored
    write("parity", {"lock": lock, "job": f.job, "checks": checks})
    assert all(c["equal"] and c["wire"] for c in checks)


if __name__ == "__main__":
    main()
