"""Two-process behavior checks on generated long-form material, with no answer labels."""

import json
import os
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "distill"))
import proxy as p
from articles import prepare
from schemes import make

folder = p.WORK / "broad" / os.environ["SLURM_ARRAY_JOB_ID"]
folder.mkdir(exist_ok=True, parents=True)


def encode(model, tok):
    methods = {key: make(p, key, model, tok) for key in p.methods}
    for i in p.examples:
        ids = torch.load(p.tmp / f"prefix{i}", weights_only=True)[None].cuda()
        n = ids.size(1)
        _, kv, qs = p.prefill(model, ids, 32)
        meta = {}
        for key, obj in methods.items():
            torch.cuda.reset_peak_memory_stats()
            start = p.seconds()
            packet = obj.compress(kv, qs, {"input_ids": ids, "context_length": n})
            with (p.tmp / f"{key}-{i}").open("wb") as f:
                torch.save(packet, f)
                size = f.tell()
            meta[key] = {
                "raw": 147456 * n,
                "size": size,
                "enc": p.seconds() - start,
                "peak": torch.cuda.max_memory_allocated() / 2**30,
            }
            assert not any(
                m._forward_hooks or m._forward_pre_hooks for m in model.modules()
            )
            del packet
        (p.tmp / f"meta{i}").write_text(json.dumps(meta))
        del kv, qs
        print("encoded", i)


def decode(model, tok, short=False):
    methods = {key: make(p, key, None, None) for key in p.methods}
    results = []
    for i in p.examples:
        prefix = torch.load(p.tmp / f"prefix{i}", weights_only=True)
        n = len(prefix)
        result = json.loads((p.tmp / f"meta{i}").read_text())
        layers = {}
        for key, obj in methods.items():
            start = p.seconds()
            packet = torch.load(p.tmp / f"{key}-{i}", weights_only=True)
            layers[key] = obj.decompress(packet)
            result[key].update(
                dec=p.seconds() - start, kl=[], agree=[], tv=[], first=[]
            )
            del packet
        prompts = torch.load(p.tmp / f"queries{i}", weights_only=True)
        _, kv, _ = p.prefill(model, prefix[None].cuda(), 32)
        if short:
            from continuation import complete_batched

            teacher = []
            guesses = {key: [] for key in layers}
        for j, prompt in enumerate(prompts):
            answer = p.respond(
                model, kv, n, prompt, 16 if short and j >= 3 else (48 if j != 5 else 24)
            )
            target = p.logits(model, kv, n, prompt, answer)
            for key, xs in layers.items():
                lp = p.logits(model, xs, n, prompt, answer)
                kl = (target.exp() * (target - lp)).sum(-1)
                tv = (target.exp() - lp.exp()).abs().sum(-1) / 2
                hit = (lp.argmax(-1) == target.argmax(-1)).float()
                result[key]["kl"].append(kl.mean().item())
                result[key]["agree"].append(hit.mean().item())
                result[key]["tv"].append(tv.mean().item())
                result[key]["first"].append(hit[0].item())
                if short and j >= 3:
                    ids = torch.cat((prefix, torch.tensor(prompt)))[None].cuda()
                    guesses[key].append(
                        complete_batched(model, tok, xs, ids, n, 16).casefold()
                    )
            if short and j >= 3:
                teacher.append(tok.decode(answer, skip_special_tokens=True).casefold())
        if short:
            labels = json.loads((p.tmp / f"labels{i}").read_text())

            def grade(outputs, labels=labels):
                return sum(
                    a.casefold() in pred
                    for a, pred in zip(labels, outputs, strict=True)
                )

            for key, g in guesses.items():
                result[key].update(correct=grade(g), base=grade(teacher))
        results.append(result)
        del layers, xs, kv
        print("evaluated", i)
    (folder / f"{p.idx}.json").write_text(json.dumps(results))


if __name__ == "__main__":
    if p.phase == "prepare":
        prepare(p)
    else:
        with torch.inference_mode():
            {"encode": encode, "decode": decode}[p.phase](p.load_model(), p.tokenizer())
