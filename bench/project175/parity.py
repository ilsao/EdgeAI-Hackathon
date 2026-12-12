"""Compare the actual export to the selected dev algorithm on RACE development inputs."""

import json
from pathlib import Path

import torch
from build import sha
from project_dev import DATA, check, f, observe, variants

HERE = Path(__file__).resolve().parent


@torch.inference_mode()
def main():
    folder, _ = check("route175")
    name = "project175"
    output = f.ROOT / "highrate/submissions" / name
    lock = json.loads((HERE / (name + ".json")).read_bytes())
    assert all(sha(output / k) == v for k, v in lock.items())
    choice = json.loads((HERE / "recipe.json").read_bytes())["method"]
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    ref = f.codec(folder / "compress.py", 1, model, tok)
    observe(ref)
    codec = f.codec(output / "compress.py", 1, model, tok)
    decoder = f.codec(output / "compress.py", 1, None, None)
    records = []
    for ix, prompt in [(0, False), (0, True), (32, False)]:
        p = torch.load(DATA / f"prefix{ix}.pt", weights_only=True)
        if prompt:
            suffix = torch.load(DATA / f"dev{ix}.pt", weights_only=True)[0][0]
            p = torch.cat([p, torch.tensor(suffix)])
        ids = p[None].cuda()
        _, kv, q = f.prefill(model, ids, 32)
        packet = codec.compress(
            kv, q, {"input_ids": ids, "context_length": ids.numel()}
        )
        expected = None
        for key, candidate in variants(ref, kv, q, ids, "full"):
            if key == choice:
                expected = candidate
                del candidate
                break
            del candidate
        assert expected is not None
        observed = decoder.decompress(packet)
        assert len(expected) == len(observed) == 36
        for a, b in zip(expected, observed):
            assert len(a) == len(b) == 3
            assert all(torch.equal(x, y) for x, y in zip(a, b))
        assert not f.hooks(model)
        records.append(
            {
                "index": ix,
                "prompt": prompt,
                "length": ids.numel(),
                "weight": ref.record[2],
                "equal": True,
            }
        )
        print(records[-1])
        del kv, q, observed, expected, packet, a, b
    result = {"job": f.job, "lock": lock, "method": choice, "checks": records}
    (HERE / "results/parity.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
