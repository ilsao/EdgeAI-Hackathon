"""Check codec export and dev packet reconstruction, without test prompts or answers."""

import json

import torch
from affinity import demand
from build import sha
from full176 import make_blocks, rebuild
from panel176 import DATA, HERE, control, f, items, load
from trial176 import equal


@torch.inference_mode()
def main():
    model, tok = load()
    base = control(model, tok)
    folder = f.ROOT / "highrate/submissions/fit176"
    lock = json.loads((HERE / "fit176.json").read_bytes())
    assert all(sha(folder / k) == v for k, v in lock.items())
    selection = json.loads((HERE / "selection.json").read_bytes())
    codec = f.codec(folder / "compress.py", 1, model, tok)
    decoder = f.codec(folder / "compress.py", 1, None, None)
    checks = []
    p = torch.load(DATA / "prefix0.pt", weights_only=True).cuda()
    q = torch.load(DATA / "dev0.pt", weights_only=True)[0][0]
    inputs = [
        ("race", 0, p[None]),
        ("prompt", 0, torch.cat([p, p.new_tensor(q)])[None]),
    ]
    inputs += list(items("direct", 3))[-2:]
    for mode, ix, ids in inputs:
        n = ids.numel()
        _, kv, queries = f.prefill(model, ids, 32)
        readiness = demand(kv, queries, base.params["demand"])
        prompt = readiness >= 0.585
        method = (
            ("online" if selection["online"] else "project175")
            if prompt
            else selection["delayed"]["selected"]
        )
        packet = codec.compress(kv, queries, {"input_ids": ids, "context_length": n})
        old = base.compress(kv, queries, {"input_ids": ids, "context_length": n})
        assert equal(decoder.inner_packet(packet), old)
        wire, rec, blocks = make_blocks(
            base, kv, ids, old, "prompt" if prompt else "delayed", selection["pilot"]
        )
        assert equal(wire, packet[0])
        if method != "project175":
            assert equal(packet[1], blocks[method])
            expected = rebuild(rec, method, blocks[method], selection["pilot"])
        else:
            assert packet[1] is None
            expected = rec
        del kv, rec, blocks, wire
        result = decoder.decompress(packet)
        assert equal(result, expected) and not f.hooks(model)
        row = {
            "mode": mode,
            "index": ix,
            "length": n,
            "selected": method,
            "corrected": packet[1] is not None,
            "equal": True,
        }
        checks.append(row)
        print(row)
        del result, expected, old, packet
    (HERE / "results/parity.json").write_text(
        json.dumps({"job": f.job, "lock": lock, "checks": checks}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
