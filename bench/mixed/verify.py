"""Direct compressor API and independent decoder. Synthetic text only."""

import hashlib
import json
import os
import sys

import torch
from experiment import CANDIDATE, HERE, f, generate

FINAL = HERE.parents[1] / "highrate/submissions/mixed_tail"


def check(assets):
    return {
        k: hashlib.sha256((assets / k).read_bytes()).hexdigest()
        for k in ("compress.py", "assets.pt")
    }


@torch.inference_mode()
def test(encode):
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    stamp = [p._version for p in model.parameters()]
    obj = f.codec(
        FINAL / "compress.py", 1, model if encode else None, tok if encode else None
    )
    reference = f.codec(
        CANDIDATE / "compress.py", 1, model if encode else None, tok if encode else None
    )
    reference.online = False
    assert not f.hooks(model)
    roots = {p.untyped_storage().data_ptr() for p in model.parameters()}
    assert all(t.untyped_storage().data_ptr() not in roots for t in obj.params.values())
    report = {
        "job": os.environ["SLURM_ARRAY_JOB_ID"],
        "sha256": check(FINAL),
        "cases": [],
    }
    footer = tok.apply_chat_template(
        [{"role": "user", "content": "DOC"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split("DOC")[1]
    question = tok.encode(
        "\nWhat city does the last train visit?" + footer,
        add_special_tokens=False,
        return_tensors="pt",
    ).cuda()
    for mode, n in [
        ("delayed", 4096),
        ("prompt", 4096),
        ("prompt", 8193),
        ("prompt", 16384),
        ("delayed", 16384),
    ]:
        name = f"{mode}-{n}"
        path = f.tmp / name
        meta = f.tmp / (name + ".json")
        torch.cuda.reset_peak_memory_stats()
        if encode:
            text = "".join(
                f"Train {i} leaves at {i % 24:02}:40 and visits City {i * 97 % 337} past River {i % 23}.\n"
                for i in range(1400)
            )
            length = n - question.numel() if mode == "prompt" else n
            ids = tok.encode(text, add_special_tokens=False, return_tensors="pt")[
                :, :length
            ].cuda()
            if mode == "prompt":
                ids = torch.cat([ids, question], 1)
            assert ids.size(1) == n
            start = f.seconds()
            _, kv, q = f.prefill(model, ids, obj.query_window)
            info = {"input_ids": ids, "context_length": n}
            payload = obj.compress(kv, q, info)
            with path.open("wb") as out:
                torch.save(payload, out)
            enc = f.seconds() - start
            assert (payload[1] is not None) == (mode == "prompt")
            raw = sum(t.nbytes for p in kv for t in p)
            result = {
                "mode": mode,
                "n": n,
                "enc": enc,
                "ratio": raw / path.stat().st_size,
                "peak": torch.cuda.max_memory_allocated(),
            }
            assert result["ratio"] > 100
            # Verify the actual standalone API against the tested static arm.
            same = reference.compress(kv, q, info)
            with path.with_suffix(".ref").open("wb") as out:
                torch.save(same, out)
            assert path.read_bytes() == path.with_suffix(".ref").read_bytes()
            del kv, q, same, payload
            meta.write_text(json.dumps(result))
        else:
            result = json.loads(meta.read_text())
            start = f.seconds()
            with path.open("rb") as src:
                packet = torch.load(src, map_location="cpu", weights_only=True)
            layers = obj.decompress(packet)
            result["restore"] = f.seconds() - start
            assert len(layers) == 36
            for k, v, m in layers:
                assert k.shape == v.shape == (1, 8, n, 128) and m.shape == (1, 8, n)
                assert m.dtype == torch.bool and k.dtype == v.dtype == torch.bfloat16
                assert m.all() and k.isfinite().all() and v.isfinite().all()
            del k, v, m
            suffix = question[:, -1:] if mode == "prompt" else question
            ids = torch.nn.functional.pad(suffix, (n - (mode == "prompt"), 0))
            start = f.seconds()
            generate(model, tok, layers, ids, n, 64, mode)
            result["total"] = result["enc"] + result["restore"] + f.seconds() - start
            result["peak"] = max(result["peak"], torch.cuda.max_memory_allocated())
            checklayers = reference.decompress(packet)
            assert all(
                torch.equal(x, y)
                for a, b in zip(layers, checklayers, strict=True)
                for x, y in zip(a, b, strict=True)
            )
            result["packet_and_tensors_identical"] = True
            del checklayers, layers, packet
            report["cases"].append(result)
        assert not f.hooks(model) and stamp == [w._version for w in model.parameters()]
        print(name, result, flush=True)
    if not encode:
        (HERE / "results/standalone.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )


if __name__ == "__main__":
    assert check(CANDIDATE) == json.loads((HERE / "results/lock.json").read_text())
    test(sys.argv[1] == "encode")
