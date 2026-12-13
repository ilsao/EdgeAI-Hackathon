"""Check whether repeated gradient-based packet fits are reproducible on a single GPU."""

import json

import torch
from parity import HERE, SUB, equal, f, load, scores_row, verification_inputs


@torch.inference_mode()
def run():
    model, tok = load()
    cfg = json.loads((HERE / "release.json").read_bytes())
    tag, i, ids = verification_inputs(cfg)[-1]
    print(tag, i, ids.numel())
    obj = f.codec(SUB / "replay195/compress.py", 1, model, tok)
    g = obj.finalize.__globals__
    original = g["head_refine"]

    def examine(*args):
        a = original(*args)
        b = original(*args)

        def match(x, y):
            print("same", equal(x, y), "none", x is None, y is None)
            if x is not None and y is not None:
                print("drift", [int((i != j).sum()) for i, j in zip(x, y)])

        match(a, b)
        grad = g["gradient_layers"]

        def fixed(*args):
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                return grad(*args)

        g["gradient_layers"] = fixed
        start = f.seconds()
        c = original(*args)
        print(
            "seconds",
            f.seconds() - start,
            "peak",
            torch.cuda.max_memory_allocated() / 2**30,
        )
        d = original(*args)
        match(c, d)
        return c

    g["head_refine"] = examine
    row = scores_row(tag, i, ids)
    obj.importance = lambda *_: row["scores"].cuda()
    _, kv, q = f.prefill(model, ids, 32)
    packet = obj.compress(kv, q, {"input_ids": ids, "context_length": ids.numel()})
    print("head present", len(packet) == 4)


if __name__ == "__main__":
    run()
