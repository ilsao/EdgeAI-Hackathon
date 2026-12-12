"""Post-submission diagnosis only. No changes to the codec or the scored prompts."""

import hashlib
import json
import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fixed"))
from splits import digest, f, manifest

SEED = 8642026
N = 96
MODES = ("delayed", "prompt")


def sample():
    # The sample does not depend on scores or predictions.
    return random.Random(SEED).sample(manifest("validation"), N)[f.shard :: 16]


def configure():
    release = json.loads((HERE.parent / "fixed/results/final.json").read_text())
    f.submission = f.ROOT / "highrate/submissions/final"
    assert release["sha256"] == {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in f.submission.iterdir()
    }
    f.store = f.WORK / "oj864"
    f.batch = sample


@torch.inference_mode()
def compute(encoding):
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    stamp = [p._version for p in model.parameters()]
    obj = f.codec(
        f.submission / "compress.py",
        1,
        model if encoding else None,
        tok if encoding else None,
    )
    prefixes = torch.load(f.tmp / "prefixes", weights_only=True)
    for i, (r, prefix) in enumerate(zip(sample(), prefixes, strict=True)):
        suffix, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
        ids = torch.cat((prefix, suffix))[None].cuda()
        assert (
            ids.size(1) == r["length"]
            and len(prefix) == r["cut"]
            and limit == r["limit"]
        )
        for mode in MODES:
            path = f.tmp / f"{i}.{mode}.pt"
            cut = r["cut"] if mode == "delayed" else r["length"]
            if encoding:
                inp = ids[:, :cut]
                _, kv, q = f.prefill(model, inp, obj.query_window)
                payload = obj.compress(kv, q, {"context_length": cut, "input_ids": inp})
                with path.open("wb") as stream:
                    torch.save(payload, stream)
                del payload, kv, q, inp
            else:
                item = {"raw": cut * 147456, "size": path.stat().st_size}
                with path.open("rb") as stream:
                    layers = obj.decompress(
                        torch.load(stream, map_location="cpu", weights_only=True)
                    )
                for key in ("pred", "base"):
                    if key == "base":
                        _, layers, qs = f.prefill(model, ids[:, :cut], obj.query_window)
                        del qs
                    # For full-prompt compression, reprocess the last token at
                    # its original position to derive logits from restored KV.
                    start = cut
                    if mode == "prompt":
                        assert all(k.shape[2] == cut for k, v, *extra in layers)
                        layers = [
                            tuple(t[:, :, :-1] for t in layer) for layer in layers
                        ]
                        start = cut - 1
                    item[key] = f.complete_batched(
                        model, tok, layers, ids, start, limit
                    )
                    del layers
                (f.tmp / f"{i}.{mode}.json").write_text(json.dumps(item))
            assert not f.hooks(model) and stamp == [
                p._version for p in model.parameters()
            ]
            print("encoded" if encoding else "decoded", i, mode, flush=True)


def grade():
    rows = sample()
    labels = f.source(rows, ("answers", "all_classes"))
    results = []

    def norm(s):
        return " ".join(s.casefold().split())

    for i, r in enumerate(rows):
        x = labels[r["id"]]
        spec = {**r, "answers": x["answers"], "classes": x["all_classes"]}
        refs = [norm(s) for s in x["answers"] if isinstance(s, str) and norm(s)]
        entry = {"id": r["id"], "task": r["task"], "string_refs": bool(refs)}
        for mode in MODES:
            item = json.loads((f.tmp / f"{i}.{mode}.json").read_text())
            item["token_text_equal"] = item["pred"] == item["base"]
            for key in ("base", "pred"):
                output = item.pop(key)
                item[key] = float(f.score(spec, output))
                if refs:
                    clean = norm(output)
                    item[key + "_exact"] = float(clean in refs)
                    item[key + "_contains"] = float(any(s in clean for s in refs))
            entry[mode] = item
        results.append(entry)
    folder = f.store / f.job
    folder.mkdir(exist_ok=True, parents=True)
    (folder / f"{f.shard}.json").write_text(json.dumps(results))
    print("graded", len(results))


if __name__ == "__main__":
    configure()
    phase = sys.argv[1]
    if phase == "prepare":
        f.prepare()
        prefixes = torch.load(f.tmp / "prefixes", weights_only=True)
        for i, (r, prefix) in enumerate(zip(sample(), prefixes, strict=True)):
            suffix, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
            assert digest(prefix.tolist()) == r["prefix_hash"]
            assert digest(suffix.tolist()) == r["suffix_hash"] and limit == r["limit"]
    elif phase == "grade":
        grade()
    else:
        assert phase in ("encode", "decode")
        compute(phase == "encode")
