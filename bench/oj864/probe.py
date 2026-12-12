"""Counterfactual for analysis only: full-prompt encoding followed by
evaluator-side suffix prefill. The submitted decompressor remains untouched."""

import json
import sys

import paired
import torch
from paired import digest, f, sample


def prepare():
    f.prepare()
    prefixes = torch.load(f.tmp / "prefixes", weights_only=True)
    for i, (r, prefix) in enumerate(zip(sample(), prefixes, strict=True)):
        suffix, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
        assert digest(prefix.tolist()) == r["prefix_hash"]
        assert digest(suffix.tolist()) == r["suffix_hash"] and limit == r["limit"]


@torch.inference_mode()
def decode():
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    stamp = [p._version for p in model.parameters()]
    obj = f.codec(f.submission / "compress.py", 1, None, None)
    for i, r in enumerate(sample()):
        path = f.tmp / f"{i}.prompt.pt"
        with path.open("rb") as stream:
            layers = obj.decompress(
                torch.load(stream, map_location="cpu", weights_only=True)
            )
        assert not f.hooks(model) and stamp == [p._version for p in model.parameters()]
        assert all(k.shape[2] == r["length"] for k, v, m in layers)
        # For the same full-prompt codec, discard the reconstructed suffix
        # in the evaluation harness. Only the harness invokes the model.
        n = r["cut"]
        layers = [tuple(t[:, :, :n] for t in layer) for layer in layers]
        suffix, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
        ids = torch.nn.functional.pad(suffix[None].cuda(), (n, 0))
        answer = f.complete_batched(model, tok, layers, ids, n, limit)
        del layers
        assert not f.hooks(model) and stamp == [p._version for p in model.parameters()]
        (f.tmp / f"{i}.prediction").write_text(answer)
        print("decoded", i)


def grade(job):
    rows = sample()
    labels = f.source(rows, ("answers", "all_classes"))
    previous = json.loads((f.store / job / f"{f.shard}.json").read_text())
    scores = []
    for i, (r, other) in enumerate(zip(rows, previous, strict=True)):
        assert (
            r["id"] == other["id"]
            and other["prompt"]["size"] == (f.tmp / f"{i}.prompt.pt").stat().st_size
        )
        x = labels[r["id"]]
        spec = {**r, "answers": x["answers"], "classes": x["all_classes"]}
        pred = float(f.score(spec, (f.tmp / f"{i}.prediction").read_text()))
        scores.append({"id": r["id"], "pred": pred, "source": job})
    folder = f.store / f.job
    folder.mkdir(exist_ok=True, parents=True)
    (folder / f"{f.shard}.json").write_text(json.dumps(scores))
    print("graded", len(rows))


if __name__ == "__main__":
    paired.configure()
    phase = sys.argv[1]
    if phase == "prepare":
        prepare()
    elif phase == "encode":
        paired.MODES = ("prompt",)
        paired.compute(True)
    elif phase == "decode":
        decode()
    else:
        assert phase == "grade"
        grade(sys.argv[2])
