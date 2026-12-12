"""No reference labels. Select on the frozen delayed development cohort only."""

import io
import json
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "fixed"))
sys.path.insert(0, str(here.parent / "distill"))
import proxy
import splits
from splits import f
from transformers import DynamicCache

options = {
    "control": (96, 0.0, 0.0, 0),
    "capacity": (96, 0.0, 0.0, 24),
    "lean": (32, 0.0, 0.0, 24),
    "dynamic": (0, 0.0, 0.0, 24),
    "residual": (0, 1.0, 0.0, 24),
    "center": (0, 0.0, 0.5, 24),
    "both": (0, 1.0, 0.5, 24),
}


def select(obj, key):
    obj.reserve, obj.distortion, obj.recenter, obj.reclaimed = options[key]


def measure(packet):
    stream = io.BytesIO()
    torch.save(packet, stream)
    return stream.tell()


def logits(model, layers, suffix, answer):
    # Use causal suffix batches for longer requests.
    tokens = torch.tensor([suffix + answer[:-1]], device="cuda")
    cache = DynamicCache.from_legacy_cache([p[:2] for p in layers])
    offset = 0
    while tokens.shape[1] - offset > 512:
        out = model(
            input_ids=tokens[:, offset : offset + 384],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        offset += 384
    out = model(
        input_ids=tokens[:, offset:],
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=len(answer),
    )
    return out.logits[0].float().log_softmax(-1)


@torch.inference_mode()
def compute():
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = f.codec(f.ROOT / "highrate/submissions/search174/compress.py", 1, model, tok)
    records = []
    for i, prefix in enumerate(torch.load(f.tmp / "prefixes", weights_only=True)):
        ids = prefix[None].cuda()
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, obj.query_window)
        stats = obj.probe(kv, ids)
        state = obj.prepare(kv, q, {"input_ids": ids, "context_length": n})
        coded = {}
        for key in options:
            select(obj, key)
            coded[key] = obj.allocate(kv, *state, stats)
        del stats, state, q
        for key, core in coded.items():
            select(obj, key)
            coded[key] = obj.finalize(kv, core)
        assert not f.hooks(model)
        # Only start evaluation once all variants are frozen for this row.
        tokens, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
        suffix = tokens.tolist()
        answer = proxy.respond(model, kv, n, suffix, min(24, limit))
        goal = logits(model, kv, suffix, answer)
        del kv
        record = {}
        for key, packet in coded.items():
            select(obj, key)
            size = measure(packet)
            assert size * 174 <= n * 147456
            layers = obj.decompress(packet)
            lp = logits(model, layers, suffix, answer)
            del layers
            kl = (goal.exp() * (goal - lp)).sum(-1)
            record[key] = [
                kl.mean().item(),
                kl[:4].mean().item(),
                (lp.argmax(-1) == goal.argmax(-1)).float().mean().item(),
                n * 147456 / size,
                len(packet[0][1][0]) * 148 / n,
            ]
        records.append(record)
        print("scored", i, n, flush=True)
    dest = f.WORK / "rate174" / f.job
    dest.mkdir(exist_ok=True)
    (dest / f"{f.shard}.json").write_text(json.dumps(records))


def report(job):
    data = [
        r
        for i in range(16)
        for r in json.loads((f.WORK / "rate174" / job / f"{i}.json").read_bytes())
    ]
    assert len(data) == 240
    values = {}
    for key in options:
        t = torch.tensor([r[key] for r in data], dtype=torch.float64)
        assert t.isfinite().all()
        kl, first, agree, ratio, detail = t.mean(0).tolist()
        values[key] = {
            "kl": kl,
            "first": first,
            "agree": agree,
            "min_ratio": t[:, 3].min().item(),
            "mean_ratio": ratio,
            "mean_detail": detail,
            "loss": 0.65 * kl + 0.35 * first,
        }
    winner = min(
        (k for k in options if k != "control"), key=lambda k: values[k]["loss"]
    )
    info = {
        "job": job,
        "report": f.job,
        "n": len(data),
        "winner": winner,
        "options": options,
        "values": values,
    }
    print(json.dumps(info, indent=2))
    (here / "results" / f"{job}.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        splits.configure("dev")
        splits.prepare("dev")
        compute()
    else:
        report(sys.argv[1])
