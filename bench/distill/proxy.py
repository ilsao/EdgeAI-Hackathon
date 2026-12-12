"""Probe distribution drift on independent tasks. No evaluation-set access."""

import json
import os
import random
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import DynamicCache

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
sys.path.insert(0, str(here.parent / "transfer"))
from common import ROOT, WORK, load_model, prefill, tokenizer
from evaluate import codec, seconds
from prose import make as passage
from synthetic import make as dense

idx = int(os.environ["SLURM_ARRAY_TASK_ID"])
folder = WORK / "distill" / os.environ["SLURM_ARRAY_JOB_ID"]
folder.mkdir(exist_ok=True, parents=True)
tmp = Path(os.environ["SCRATCH_EVAL"])
phase, *methods = sys.argv[1:]
count = int(os.getenv("COUNT", "32"))
examples = list(range(idx, count, int(os.environ["SLURM_ARRAY_TASK_COUNT"])))


def engine(name, model, tok):
    if name == "global":
        from types import MethodType

        from global_replay import importance

        obj = engine("standalone", model, tok)
        obj.importance = MethodType(importance, obj)
        return obj
    if name == "standalone":
        return codec(ROOT / "highrate/submissions/distill/compress.py", 1, model, tok)
    if name.startswith("r"):
        obj = codec(
            ROOT / "highrate/submissions/agnostic100/compress.py", 1, model, tok
        )
        obj.ratio = float(name[1:])
        return obj
    obj = codec(ROOT / "highrate/submissions/transfer/compress.py", 1, model, tok)
    if name.startswith("m") and "-" not in name:
        return obj
    if name.startswith("t"):
        obj.priority = float(name[1:])
        return obj
    from variants import configure

    return configure(obj, name)


def prepare(seed=3826971):
    tok = tokenizer()
    for i in examples:
        zh = i % 2
        source = dense if (i // 2) % 4 == 3 else passage
        ids, probes = source(tok, i, seed)
        end = tok.apply_chat_template(
            [{"role": "user", "content": "CONTENT"}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        ).split("CONTENT")[1]
        prompts = []
        for text in (
            [
                "Summarize the contents above in a few sentences and include specific details.",
                "Give five examples of events from the text and explain what they have in common.",
            ]
            if not zh
            else [
                "請用幾句話摘要上面所有內容，並保留重要細節。",
                "舉出文中五個事件和它們的共通點。",
            ]
        ):
            prompts.append(tok.encode("\n\n" + text + end, add_special_tokens=False))
        start = random.Random(7714 + i).randrange(60, len(ids) - 180)
        excerpt = tok.decode(ids[start : start + 14])
        task = (
            "Continue the following quote exactly as written in the passage. Only give the words that follow it.\n"
            if not zh
            else "請逐字寫出以下引文在原文中接續的文字，只輸出後續原文。\n"
        )
        prompts.append(
            tok.encode("\n\n" + task + excerpt + end, add_special_tokens=False)
        )
        prompts.extend(q for q, a in probes)
        torch.save(torch.tensor(ids), tmp / f"prefix{i}")
        torch.save(prompts, tmp / f"queries{i}")


def encode(model, tok):
    objects = {name: engine(name, model, tok) for name in methods}
    for i in examples:
        ids = torch.load(tmp / f"prefix{i}", weights_only=True)[None].cuda()
        _, kv, qs = prefill(model, ids, 32)
        info = {"context_length": ids.size(1), "input_ids": ids}
        r = {}
        shared = None
        for name, obj in objects.items():
            torch.cuda.reset_peak_memory_stats()
            start = seconds()
            if name in ("standalone", "global"):
                elapsed = 0.0
            elif shared is None:
                if any(m.startswith("m") for m in methods):
                    from match import observe, refine

                    shared, probe = observe(obj, kv, qs, info)
                else:
                    shared = obj.importance(kv, qs, info)
                elapsed = seconds() - start
            start = seconds()
            packet = (
                obj.compress(kv, qs, info)
                if name in ("standalone", "global")
                else obj.pack(kv, shared, info)
            )
            if name.startswith("m"):
                packet = refine(obj, kv, packet, probe, name[1:].split("-")[0])
            if "small" in name:

                def shrink(g):
                    return (10 * (g.float() / 88).log2()).round().clamp(0, 15).byte()

                packet = (*packet[:-2], shrink(packet[-2]) * 16 + shrink(packet[-1]))
            with (tmp / f"{name}-{i}").open("wb") as f:
                torch.save(packet, f)
                size = f.tell()
            r[name] = {
                "ratio": 147456 * ids.size(1) / size,
                "enc": seconds() - start + elapsed,
                "peak": torch.cuda.max_memory_allocated() / 2**30,
            }
            del packet
        del shared, kv, qs
        print("encoded", i, r)
        (tmp / f"meta{i}").write_text(json.dumps(r))


def respond(model, kv, n, prompt, limit):
    cache = DynamicCache.from_legacy_cache(kv)
    answer = []
    ids = torch.tensor([prompt], device="cuda")
    eos = model.generation_config.eos_token_id
    for _ in range(limit):
        pos = torch.arange(n, n + ids.size(1), device="cuda")
        o = model(
            input_ids=ids,
            past_key_values=cache,
            cache_position=pos,
            position_ids=pos[None],
            use_cache=True,
            logits_to_keep=1,
        )
        token = o.logits[0, -1].argmax().item()
        answer.append(token)
        n += ids.size(1)
        if token in eos:
            break
        ids = ids.new_tensor([[token]])
    return answer


def logits(model, layers, n, prompt, answer):
    seq = torch.tensor([prompt + answer[:-1]], device="cuda")
    count = seq.size(1)
    qpos = torch.arange(n, n + count, device="cuda")
    cache = DynamicCache.from_legacy_cache([p[:2] for p in layers])
    causal = torch.ones(count, count, device="cuda", dtype=torch.bool).tril()
    with ExitStack() as stack:
        for layer, part in zip(model.model.layers, layers):
            mask = (
                part[2]
                if len(part) == 3
                else torch.ones(part[0].shape[:-1], device="cuda", dtype=torch.bool)
            )

            def inject(module, args, kwargs, *, visible=mask):
                valid = torch.cat(
                    (
                        visible[:, :, None].expand(-1, -1, count, -1),
                        causal[None, None].expand(1, 8, -1, -1),
                    ),
                    -1,
                )
                kwargs["attention_mask"] = valid.repeat_interleave(4, dim=1)
                return args, kwargs

            handle = layer.self_attn.register_forward_pre_hook(inject, with_kwargs=True)
            stack.callback(handle.remove)
        output = model(
            input_ids=seq,
            past_key_values=cache,
            use_cache=True,
            cache_position=qpos,
            position_ids=qpos[None],
            attention_mask={"full_attention": None},
            logits_to_keep=len(answer),
        )
    return output.logits[0].float().log_softmax(-1)


def decode(model, tok):
    results = []
    objects = {name: engine(name, None, None) for name in methods}
    for i in examples:
        prefix = torch.load(tmp / f"prefix{i}", weights_only=True)
        n = len(prefix)
        r = json.loads((tmp / f"meta{i}").read_text())
        restored = {}
        for name, obj in objects.items():
            blob = torch.load(tmp / f"{name}-{i}", weights_only=True)
            if "small" in name:

                def expand(g):
                    return (88 * torch.exp2(g.float() * 0.1)).round().byte()

                blob = (*blob[:-1], expand(blob[-1] // 16), expand(blob[-1] % 16))
            restored[name] = obj.decompress(blob)
            if hasattr(obj, "factor"):
                for l, layer in enumerate(restored[name]):
                    count = layer[2][0].sum(-1)
                    pos = torch.arange(layer[0].size(2), device="cuda")
                    inside = (pos[None] >= 4) & (pos[None] < count[:, None] - 4)
                    for stream, x in enumerate(layer[:2]):
                        x[0].mul_(
                            torch.where(inside, obj.factor[stream, l, :, None], 1.0)[
                                :, :, None
                            ]
                        )
        prompts = torch.load(tmp / f"queries{i}", weights_only=True)
        _, kv, _ = prefill(model, prefix[None].cuda(), 32)
        for j, prompt in enumerate(prompts):
            answer = respond(model, kv, n, prompt, 48 if j < 3 else 16)
            target = logits(model, kv, n, prompt, answer)
            for name, layers in restored.items():
                lp = logits(model, layers, n, prompt, answer)
                kl = (target.exp() * (target - lp)).sum(-1)
                agree = (lp.argmax(-1) == target.argmax(-1)).float()
                r[name].setdefault("kl", []).append(kl.mean().item())
                r[name].setdefault("agree", []).append(agree.mean().item())
        del kv, restored, layers
        results.append(r)
        print("evaluated", i)
    (folder / f"{idx}.json").write_text(json.dumps(results))


if __name__ == "__main__":
    if phase == "prepare":
        if os.getenv("FRESH"):
            prepare(seed=9023389)
            from train import add_source_code

            add_source_code(610921, 2)
        else:
            prepare()
    else:
        with torch.inference_mode():
            {"encode": encode, "decode": decode}[phase](load_model(), tokenizer())
