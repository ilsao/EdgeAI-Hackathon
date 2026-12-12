"""Compare attention probes on the fixed development articles."""

import io
import json
import sys
from pathlib import Path

import probes
import splits
import torch
from splits import f
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent
dest = f.WORK / "response175" / f.job


def tasks(tok, prefix, index):
    tail = tok.apply_chat_template(
        [{"role": "user", "content": "CONTENT"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split("CONTENT")[1]

    def enc(t):
        return tok.encode(t, add_special_tokens=False)

    def excerpt(fraction):
        start = int(len(prefix) * fraction)
        return tok.decode(prefix[start : start + 26])

    typ = [
        "Which part of the text comes first?",
        "Which of these is most connected with the main topic?",
        "Which part comes last?",
    ][index % 3]
    places = [0.75, 0.18, 0.95, 0.5]
    places = places[index % 4 :] + places[: index % 4]
    options = "\n".join(f"{c}) {excerpt(frac)}" for c, frac in zip("ABCD", places))
    req = enc(
        "\n\n" + typ + "\n" + options + "\nRespond with the option letter alone." + tail
    )
    cat = enc(
        "\n\nClassify the document. Choose the most suitable category. A: fiction, B: news, C: academic text, D: dialogue, E: other. Output one letter."
        + tail
    )
    return [req, cat]


def trajectory(model, kv, s, limit):
    cache = DynamicCache.from_legacy_cache([p[:2] for p in kv])
    out = []
    eos = model.generation_config.eos_token_id
    for _ in range(limit):
        t = s if not out else out[-1:]
        y = model(
            input_ids=torch.tensor([t], device="cuda"),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        out.append(y.logits[0, -1].argmax().item())
        if out[-1] in eos:
            break
    return out


def logits(model, layers, s, answer):
    cache = DynamicCache.from_legacy_cache([p[:2] for p in layers])
    t = torch.tensor([s + answer[:-1]], device="cuda")
    out = model(
        input_ids=t, past_key_values=cache, use_cache=True, logits_to_keep=len(answer)
    )
    return out.logits[0].float().log_softmax(-1)


def measure(packet):
    stream = io.BytesIO()
    torch.save(packet, stream)
    return stream.tell()


def metrics(model, layers, targets):
    result = []
    for s, answer, goal in targets:
        pred = logits(model, layers, s, answer)
        kl = (goal.exp() * (goal - pred)).sum(-1)
        agree = goal.argmax(-1) == pred.argmax(-1)
        result.append(
            [
                kl.mean().item(),
                kl[0].item(),
                agree.float().mean().item(),
                float(agree[0]),
            ]
        )
    return result


def evaluate(model, kv, questions):
    targets = []
    for s, limit in questions:
        answer = trajectory(model, kv, s, limit)
        targets.append((s, answer, logits(model, kv, s, answer)))
    return targets


def baseline(model, tok):
    return f.codec(
        f.ROOT / "highrate/submissions/balanced174/compress.py", 1, model, tok
    )


@torch.inference_mode()
def run(count):
    splits.configure("dev")
    splits.prepare("dev")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = baseline(model, tok)
    records = []
    for i, prefix in enumerate(
        torch.load(f.tmp / "prefixes", weights_only=True)[:count]
    ):
        torch.cuda.reset_peak_memory_stats()
        ids = prefix[None].cuda()
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, 32)
        start = f.seconds()
        stats = obj.probe(kv, ids)
        state = obj.prepare(kv, q, {"input_ids": ids})
        t = f.seconds()
        obs = probes.teacher(kv, probes.queries(obj, kv, ids))
        print("probe", n, t - start, f.seconds() - t)
        peak = torch.stack([x[-1] for x in obs])
        rms = torch.stack([x[-2] for x in obs])
        rms = rms / rms.mean((1, 2), True).clamp_min(1e-9)
        base, side, res = state
        variants = {
            "control": (stats, base),
            "lean": (stats * 0, base),
            "foreign": (peak, base),
            "mix": (stats + 0.5 * peak, base),
            "rms": (peak, base * rms.clamp(0.1, 10).pow(0.3)),
        }
        cores = {}
        for name, (probe, score) in variants.items():
            cores[name] = obj.allocate(kv, score, side, res, probe)
        del state, res
        coded = {key: obj.finalize(kv, core) for key, core in cores.items()}
        # Retrieve dev questions only after all initial packets have been generated.
        suffix, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
        targets = evaluate(
            model,
            kv,
            [(suffix.tolist(), min(limit, 12))]
            + [(s, 3) for s in tasks(tok, prefix.tolist(), i + f.shard)],
        )
        record = {}
        for key, payload in coded.items():
            layers = obj.decompress(payload)
            record[key] = metrics(model, layers, targets)
            dv = probes.fit(layers, obs)
            for a in [0.5, 1]:
                probes.apply(layers, dv, 0.5)
                record[key + str(a)] = metrics(model, layers, targets)
            del layers
        del kv, q, obs
        print(
            "dev",
            i,
            n,
            round(f.seconds() - start, 2),
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )
        records.append(record)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{f.shard}.json").write_text(json.dumps(records))


def report(job):
    records = [
        x
        for i in range(16)
        for x in json.loads((dest.parent / job / f"{i}.json").read_bytes())
    ]
    out = {}
    for k in records[0]:
        data = torch.tensor([r[k] for r in records], dtype=torch.float64)
        m = data.mean(0)
        out[k] = {"mean": m.tolist(), "total": float(m[:, 0].mean())}
        print(
            k,
            round(out[k]["total"], 5),
            [[round(v, 4) for v in row] for row in m.tolist()],
        )
    (HERE / "results" / f"{job}.json").write_text(
        json.dumps({"dev": len(records), "values": out}, indent=2) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        run(int(sys.argv[1]))
