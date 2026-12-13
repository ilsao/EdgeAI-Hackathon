"""Check the actual submission against independent development implementations."""

import json

import correct
import output
import torch
import wide
from full185 import run_delay
from packaging185 import HERE, ROOT, sha
from panel176 import items, load, size
from shared185 import f, predecessor
from trade185 import codec, scores_row
from trial176 import equal


@torch.inference_mode()
def run():
    model, tok = load()
    name = "pool185"
    lock = json.loads((HERE / (name + ".json")).read_bytes())
    path = ROOT / name
    assert all(sha(path / k) == v for k, v in lock.items())
    cfg = json.loads((HERE / "selection.json").read_bytes())
    enc = f.codec(path / "compress.py", 1, model, tok)
    dec = f.codec(path / "compress.py", 1, None, None)
    old = predecessor(model, tok)
    original = codec(model, tok)
    kit = codec(model, tok)
    if cfg["direct"] == "short":
        output.install(kit)
    if cfg["direct"] == "prefix":
        wide.install(kit)
    checks = []
    for tag, i, ids in list(items("delay", 1)) + list(items("direct", 2)):
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, 32)
        row = scores_row(tag, i, ids)
        info = {"input_ids": ids, "context_length": n}
        packet = enc.compress(kv, q, info)
        if tag == "prompt" or row["weight"] >= 0.5:
            kit.importance = lambda *_, row=row: row["scores"].cuda()
            ref = kit.compress(kv, q, info)
            expected = kit.decompress(ref)
            identical = equal(packet, ref)
        elif cfg["delayed"] == "peak":
            label, expected, ref = next(run_delay(old, original, kv, q, ids, row))
            assert label == "peak"
            identical = equal(packet, ref)
        else:
            for label, expected, cost, _ in correct.variants(
                old, original, kv, q, ids, row
            ):
                if label == cfg["delayed"]:
                    break
            assert label == cfg["delayed"]
            identical = size(packet) == cost
        del kv, q
        restored = dec.decompress(packet)
        check = {
            "tag": tag,
            "n": n,
            "i": i,
            "direct": packet[2],
            "ratio": n * 147456 / size(packet),
            "size_or_packet": identical,
            "tensors_equal": equal(restored, expected),
        }
        print(check, flush=True)
        checks.append(check)
        assert not f.hooks(model)
        del expected, packet, restored
    assert len(checks) == 4 and all(
        x["tensors_equal"] and x["size_or_packet"] for x in checks
    )
    (HERE / "results/parity.json").write_text(
        json.dumps({"job": f.job, "lock": lock, "checks": checks}, indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
