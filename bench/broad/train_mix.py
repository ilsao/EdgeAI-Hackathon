"""Learn low-bandwidth corrections by distilling continuation distributions."""

import os
import random

import torch
from articles import prepare
from blend import calibrated, components
from compare import p
from schemes import make
from train import add_source_code
from transformers import DynamicCache


def inputs():
    assert len(p.examples) == 8
    original = p.examples
    p.examples = original[:3]
    prepare(p)
    p.examples = original[3:]
    prose, dense = p.passage, p.dense

    def choose(tok, i, seed):
        return (prose if i < 96 else dense)(tok, i, seed)

    p.passage = p.dense = choose
    p.prepare(6840433)
    add_source_code(181191, 2)
    p.examples = original


@torch.no_grad()
def samples(obj, model):
    data = []
    for i in p.examples:
        ids = torch.load(p.tmp / f"prefix{i}", weights_only=True)[None].cuda()
        n = ids.numel()
        _, kv, q = p.prefill(model, ids, 32)
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
        layers = [tuple(t.clone() for t in pair) for pair in obj.decompress(packet)]
        parts = list(components(obj, packet, layers))
        probes = []
        for j, request in enumerate(
            torch.load(p.tmp / f"queries{i}", weights_only=True)
        ):
            response = p.respond(model, kv, n, request, 32 if j < 3 else 16)
            probes.append(
                (request, response, p.logits(model, kv, n, request, response))
            )
        data.append((parts, layers, probes))
        del kv, q, packet
        print("calibration", i, n, torch.cuda.max_memory_allocated() / 2**30)
    return data


def run():
    inputs()
    model = p.load_model()
    model.requires_grad_(False)
    obj = make(p, "broad", model, p.tokenizer())
    data = samples(obj, model)
    weights = torch.zeros(36, 16, 2, 10, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([weights], lr=0.024, betas=(0.85, 0.98))
    rng = random.Random(625866 + p.idx)
    order = [(i, j) for i in range(len(data)) for j in range(6)]
    snapshots = []
    folder = p.WORK / "broad" / os.environ["SLURM_ARRAY_JOB_ID"]
    folder.mkdir(exist_ok=True, parents=True)
    for epoch in range(4):
        losses = []
        rng.shuffle(order)
        for i, j in order:
            opt.zero_grad(set_to_none=True)
            parts, layers, probes = data[i]
            prompt, answer, target = probes[j]
            seq = torch.tensor([prompt + answer[:-1]], device="cuda")
            scaled = calibrated(parts, layers, 0.15 * weights.tanh())
            cache = DynamicCache.from_legacy_cache([pair[:2] for pair in scaled])
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                y = model(
                    input_ids=seq,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=len(answer),
                )
                lp = y.logits[0].float().log_softmax(-1)
                loss = (target.exp() * (target - lp)).sum(-1).mean()
            loss.backward()
            with torch.no_grad():
                g = weights.grad
                assert g.isfinite().all()
                g /= g.norm().clamp_min(1.0e-7)
                g += 0.006 * weights
                opt.step()
                weights.clamp_(-2, 2)
                losses.append(float(loss))
            del y, lp, scaled, cache
        snapshots.append(weights.detach().cpu().clone())
        torch.save(torch.stack(snapshots), folder / f"{p.idx}.pt")
        print(
            "epoch",
            epoch,
            sum(losses) / len(losses),
            torch.cuda.max_memory_allocated() / 2**30,
        )


if __name__ == "__main__":
    run()
