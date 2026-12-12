"""Independent synthetic evaluation. Oracle swaps are diagnostic only and never submitted."""

import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "distill"))
import proxy as p

# isort: split
from ablate import extract
from continuation import complete_batched

folder = p.WORK / "latent" / os.environ["SLURM_ARRAY_JOB_ID"]
folder.mkdir(exist_ok=True, parents=True)
seed = int(os.getenv("CAL_SEED", "3826971"))


def prepare():
    if os.getenv("PANEL"):
        assert p.count == 80
        prose, dense = p.passage, p.dense

        def select_source(tok, i, trial_seed):
            return (prose if i < 48 else dense)(tok, i, trial_seed)

        p.passage = p.dense = select_source
    p.prepare(seed)
    tok = p.tokenizer()
    for i in p.examples:
        source = p.dense if (i // 2) % 4 == 3 else p.passage
        ids, probes = source(tok, i, seed)
        assert torch.load(p.tmp / f"prefix{i}", weights_only=True).tolist() == ids
        (p.tmp / f"labels{i}").write_text(json.dumps([a for q, a in probes]))


def encode(model, tok):
    obj = p.engine("standalone", model, tok)
    for i in p.examples:
        ids = torch.load(p.tmp / f"prefix{i}", weights_only=True)[None].cuda()
        n = ids.size(1)
        _, kv, qs = p.prefill(model, ids, 32)
        info = {"input_ids": ids, "context_length": n}
        rec = {}
        for method in p.methods:
            torch.cuda.reset_peak_memory_stats()
            start = p.seconds()
            if method == "standalone":
                from common import ROOT
                from evaluate import codec

                if not hasattr(obj, "candidate"):
                    obj.candidate = codec(
                        ROOT / "highrate/submissions/latent/compress.py", 1, model, tok
                    )
                payload = obj.candidate.compress(kv, qs, info)
            elif method == "control":
                obj.ratio = 171.0
                payload = obj.compress(kv, qs, info)
            elif method == "all":
                orig = obj.select

                def all_rows(scores, ratio):
                    m = torch.ones_like(scores, dtype=torch.bool)
                    m[:, :, :4] = m[:, :, -4:] = False
                    return m

                obj.select = all_rows
                payload = obj.compress(kv, qs, info)
                obj.select = orig
            else:
                from experiments import compress

                payload = compress(method, obj, kv, qs, info)
            with (p.tmp / f"{method}-{i}").open("wb") as f:
                torch.save(payload, f)
                size = f.tell()
            rec[method] = {
                "ratio": 147456 * n / size,
                "size": size,
                "raw": 147456 * n,
                "enc": p.seconds() - start,
                "peak": torch.cuda.max_memory_allocated() / 2**30,
            }
            assert not any(
                m._forward_hooks or m._forward_pre_hooks for m in model.modules()
            )
            del payload
        (p.tmp / f"meta{i}").write_text(json.dumps(rec))
        print("encoded", i, rec)
        del kv, qs


def decode(model, tok):
    obj = p.engine("standalone", None, None)
    results = []
    for i in p.examples:
        prefix = torch.load(p.tmp / f"prefix{i}", weights_only=True)
        n = len(prefix)
        r = json.loads((p.tmp / f"meta{i}").read_text())
        restored = {}
        for name in p.methods:
            start = p.seconds()
            blob = torch.load(p.tmp / f"{name}-{i}", weights_only=True)
            if name == "standalone":
                from common import ROOT
                from evaluate import codec

                if not hasattr(obj, "candidate"):
                    obj.candidate = codec(
                        ROOT / "highrate/submissions/latent/compress.py", 1, None, None
                    )
                restored[name] = obj.candidate.decompress(blob)
            elif name in ("control", "all"):
                restored[name] = obj.decompress(blob)
            else:
                from experiments import decompress

                restored[name] = decompress(name, obj, blob)
            r[name]["dec"] = p.seconds() - start
            if name == "control" and os.getenv("ORACLE"):
                m = (
                    torch.from_numpy(
                        np.unpackbits(
                            np.frombuffer(
                                zlib.decompress(blob[3].numpy()), dtype=np.uint8
                            )
                        )
                    )
                    .cuda()
                    .bool()
                    .reshape(36, 8, n)
                )
                sizes = blob[0]
            del blob
        _, kv, _ = p.prefill(model, prefix[None].cuda(), 32)
        # Isolate deletion vs quantization by swapping back FP16/BF16 values
        # at the very same retained positions. No question available yet.
        if os.getenv("ORACLE"):
            exact = extract(kv, m, sizes)
            approx = restored["control"]
            restored["original"] = exact
            restored["original_K"] = [(e[0], a[1], a[2]) for a, e in zip(approx, exact)]
            restored["original_V"] = [(a[0], e[1], a[2]) for a, e in zip(approx, exact)]
            for k in ("original", "original_K", "original_V"):
                r[k] = {}
        prompts = torch.load(p.tmp / f"queries{i}", weights_only=True)
        guesses = {k: [] for k in restored}
        baseline = []
        for j, prompt in enumerate(prompts):
            answer = p.respond(model, kv, n, prompt, 48 if j < 3 else 16)
            target = p.logits(model, kv, n, prompt, answer)
            for name, layers in restored.items():
                lp = p.logits(model, layers, n, prompt, answer)
                kl = (target.exp() * (target - lp)).sum(-1)
                agree = (lp.argmax(-1) == target.argmax(-1)).float()
                r[name].setdefault("kl", []).append(kl.mean().item())
                r[name].setdefault("agree", []).append(agree.mean().item())
                if j >= 3:
                    ids = torch.cat([prefix, torch.tensor(prompt)])[None].cuda()
                    guess = complete_batched(model, tok, layers, ids, n, 16)
                    guesses[name].append(guess.casefold())
            if j >= 3:
                baseline.append(tok.decode(answer, skip_special_tokens=True).casefold())
        labels = json.loads((p.tmp / f"labels{i}").read_text())

        def grade(outputs, labels=labels):
            return sum(
                a.casefold() in pred for a, pred in zip(labels, outputs, strict=True)
            )

        for name, g in guesses.items():
            r[name]["correct"] = grade(g)
            r[name]["base"] = grade(baseline)
        results.append(r)
        print("evaluated", i)
        del restored, kv, layers
    (folder / f"{p.idx}.json").write_text(json.dumps(results))


if __name__ == "__main__":
    if p.phase == "prepare":
        prepare()
    else:
        with torch.inference_mode():
            {"encode": encode, "decode": decode}[p.phase](p.load_model(), p.tokenizer())
