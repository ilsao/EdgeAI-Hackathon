"""Calibrate KV eviction thresholds by KL minimization, on generated articles only."""

import os
import random
import sys
import sysconfig
from contextlib import ExitStack
from pathlib import Path

import proxy as p
import torch
import torch.nn.functional as F
from transformers import DynamicCache


def add_source_code(seed=504318, slot_index=3):
    # Independent chunks of the Python standard library, with broad explanatory prompts.
    tok = p.tokenizer()
    files = sorted(
        f
        for f in Path(sysconfig.get_path("stdlib")).rglob("*.py")
        if "site-packages" not in f.parts and f.stat().st_size > 24000
    )
    for slot, i in enumerate(p.examples):
        if slot % 4 != slot_index:
            continue
        rng = random.Random(seed + i)
        text = "\n".join(f.read_text(errors="replace") for f in rng.sample(files, 4))
        header, end = tok.apply_chat_template(
            [{"role": "user", "content": "CONTENT"}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        ).split("CONTENT")
        ids = tok.encode(
            header + text,
            add_special_tokens=False,
            truncation=True,
            max_length=rng.randint(4800, 15000),
        )
        assert 4096 <= len(ids) <= 16384
        start = rng.randrange(100, len(ids) - 200)
        quote = tok.decode(ids[start : start + 14])
        prompts = [
            "Explain the main features of this module.",
            "What changes would make this code easier to maintain?",
            "Complete this excerpt exactly according to the code above.\n" + quote,
            "Continue from the end of the code.",
            "List the main functions in the program.",
            "Which functions handle invalid arguments?",
        ]
        torch.save(torch.tensor(ids), p.tmp / f"prefix{i}")
        torch.save(
            [tok.encode("\n\n" + q + end, add_special_tokens=False) for q in prompts],
            p.tmp / f"queries{i}",
        )


@torch.no_grad()
def data(model, tok):
    obj = p.engine("t0.6", model, tok)
    keep = obj.select
    result = []
    for i in p.examples:
        ids = torch.load(p.tmp / f"prefix{i}", weights_only=True)[None].cuda()
        n = ids.numel()
        _, kv, qs = p.prefill(model, ids, 32)
        info = {"input_ids": ids, "context_length": n}
        scores = obj.importance(kv, qs, info)
        avg = scores[:, :, 4:-4].mean(-1, keepdim=True).clamp_min(1e-8)
        norm = (obj.params["sensitivity"][:, :, None] / avg).pow(0.6)
        tokens = [tok.encode(str(k), add_special_tokens=False)[0] for k in range(10)]
        number = torch.isin(ids, ids.new_tensor(tokens)).float()
        weights = 1 + 1.5 * (0.6 * number + 0.4 * F.max_pool1d(number[None], 5, 1, 2))
        base = (scores * norm * weights).clamp_min(1e-11).log()
        k = int(keep(scores, ids.flatten()).sum())
        all_pos = torch.ones_like(scores, dtype=torch.bool)
        all_pos[:, :, :4] = False
        all_pos[:, :, -4:] = False
        obj.select = lambda *_, all_pos=all_pos: all_pos
        restored = obj.decompress(obj.pack(kv, scores, info))
        prompts = torch.load(p.tmp / f"queries{i}", weights_only=True)
        probes = []
        for j, prompt in enumerate(prompts):
            answer = p.respond(model, kv, n, prompt, 32 if j < 3 else 12)
            teacher = p.logits(model, kv, n, prompt, answer)
            probes.append((prompt, answer, teacher))
        result.append(
            (n, k, base, [(x.clone(), y.clone()) for x, y, m in restored], probes)
        )
        del restored, kv, qs, scores
        print("prepared", i, n)
    return result


def distill(model, pair, params, probe, tau):
    head = params[0]
    n, k, base, quant, _ = pair
    prompt, answer, teacher = probe
    logits = base[:, :, 4:-4] + head[:, :, None]
    with torch.no_grad():
        threshold = logits.flatten().topk(k).values[-1]
        weights = ((logits - threshold) / tau).sigmoid()
        deriv = weights * (1 - weights)
        masses = deriv.sum(-1)
        masses /= masses.sum().clamp_min(1e-8)
    shift = (masses * (head - head.detach())).sum()
    logmask = F.pad(F.logsigmoid((logits - threshold - shift) / tau), (4, 4))
    seq = torch.tensor([prompt + answer[:-1]], device="cuda")
    count = seq.size(1)
    qpos = torch.arange(n, n + count, device="cuda")
    if len(params) > 1:
        scale = (0.20 * params[1:].tanh()).exp()

        def rescale(x, s):
            y = x[:, :, 4:-4] * s[None, :, None, None]
            return torch.cat((x[:, :, :4], y.to(x.dtype), x[:, :, -4:]), 2)

        quant = [
            (rescale(key, scale[0, i]), rescale(value, scale[1, i]))
            for i, (key, value) in enumerate(quant)
        ]
    cache = DynamicCache.from_legacy_cache(quant)
    causal = torch.full((count, count), -torch.inf, device="cuda").triu(1)
    with ExitStack() as stack:
        for i, layer in enumerate(model.model.layers):

            def inject(module, args, kwargs, *, i=i):
                valid = torch.cat(
                    (
                        logmask[i, :, None].expand(-1, count, -1),
                        causal[None].expand(8, -1, -1),
                    ),
                    -1,
                )
                kwargs["attention_mask"] = valid.repeat_interleave(4, dim=0)[None].to(
                    torch.bfloat16
                )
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
    student = output.logits[0].float().log_softmax(-1)
    return (teacher.exp() * (teacher - student)).sum(-1).mean()


def train():
    os.environ["PROSE_JOB"] = "1017007"
    joint = sys.argv[1] == "joint"
    p.prepare(978985 if joint else 812553)
    if joint:
        add_source_code()
    model, tok = p.load_model(), p.tokenizer()
    model.requires_grad_(False)
    dataset = data(model, tok)
    head = torch.zeros(3 if joint else 1, 36, 8, device="cuda")
    start = torch.zeros_like(head)
    if joint:
        previous = p.WORK / "distill" / os.getenv("LEARN_JOB", "1017277")
        start[0] = 1.5 * torch.stack(
            [torch.load(previous / f"{i}.pt", weights_only=True)[-1] for i in range(16)]
        ).mean(0)
        head.copy_(start)
    head.requires_grad_()
    opt = torch.optim.Adam([head], lr=0.038 if joint else 0.065, betas=(0.85, 0.98))
    snapshots = []
    rng = random.Random(1128 + p.idx)
    tasks = [(doc, j) for doc in range(len(dataset)) for j in (0, 1, 2, 3, 4, 5)]
    for epoch in range(4 if joint else 5):
        rng.shuffle(tasks)
        tau = ((0.24, 0.18, 0.12, 0.1) if joint else (0.36, 0.27, 0.20, 0.15, 0.12))[
            epoch
        ]
        for doc, j in tasks:
            opt.zero_grad(set_to_none=True)
            # The fused kernel does not support every backward mask stride.
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                loss = distill(model, dataset[doc], head, dataset[doc][-1][j], tau)
            loss.backward()
            with torch.no_grad():
                g = head.grad
                assert g.isfinite().all()
                g /= g.norm().clamp_min(1e-7)
                g += 0.015 * (head - start) if joint else 0.025 * head
                opt.step()
                head[0] -= head[0].mean()
                head.clamp_(-2.5, 2.5)
            if len(snapshots) == 0 and doc == 0:
                print(
                    "step", j, float(loss.detach()), torch.cuda.max_memory_allocated()
                )
        snapshots.append(head.detach().squeeze(0).cpu().clone())
        torch.save(torch.stack(snapshots), p.folder / f"{p.idx}.pt")
        print(
            epoch,
            "std",
            head.detach().std().item(),
            "peak",
            torch.cuda.max_memory_allocated() / 2**30,
        )


if __name__ == "__main__":
    train()
