"""Independent compression-time probes. Dev runs only. No questions or labels used here."""

import json
import sys
from pathlib import Path

import torch
from fd import codec, f, items, load, predecessor, scores_row
from transfer_dev import variants
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent
CACHE = f.WORK / "sentry192"


def loc(job, i):
    d = CACHE / str(job)
    d.mkdir(exist_ok=True, parents=True)
    return d / f"{i}.json"


def challenges(obj, ids):
    tok = obj.tok

    def enc(t):
        return tok.encode(t, add_special_tokens=False)

    tail = enc(
        tok.apply_chat_template(
            [{"role": "user", "content": "TEXT"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ).split("TEXT")[1]
    )
    seq = ids.flatten().tolist()
    n = ids.numel()

    def part(a, count):
        pos = int(n * a)
        return seq[pos : pos + count]

    chunks = [
        enc(
            "\n\nSummarize this material in one paragraph. Include the names of the people or things involved."
        )
        + tail,
        enc("\n\n根據前述內容提供一個具體事實，並引用相關原文。") + tail,
        enc("\n\nWhat is the significance of this passage in context?\n")
        + part(0.735, 20)
        + tail,
        enc("\n\nWhich date, quantity or identifier was mentioned near this excerpt?\n")
        + part(0.284, 17)
        + tail,
    ]
    for fractions, request in [
        ([0.59, 0.86, 0.15, 0.38], "first"),
        ([0.18, 0.74, 0.46, 0.29], "last"),
    ]:
        options = []
        for letter, frac in zip("ABCD", fractions):
            options += enc("\n" + letter + ". ") + part(frac, 12)
        chunks.append(
            enc(
                "\n\nWhich of these excerpts appears "
                + request
                + "? Answer with its letter only."
            )
            + options
            + tail
        )
    for frac in [0.325, 0.837]:
        # Cloze among four alternatives from this prefix. Ground truth is not sent to the decoder.
        snippet = part(frac, 30)
        options = []
        choices = [part(0.476, 10), snippet[-10:], part(0.91, 10), part(0.075, 10)]
        if frac > 0.5:
            choices.reverse()
        for letter, example in zip("ABCD", choices):
            options += enc("\n" + letter + ". ") + example
        chunks.append(
            enc("\n\nWhich choice follows these words? Give only the letter.\n")
            + snippet[:-10]
            + options
            + tail
        )
    future = []
    for frac in [0.073, 0.257, 0.405, 0.55, 0.712, 0.882]:
        excerpt = part(frac, 34)
        chunks.append(
            enc("\n\nContinue this quote from the text, word for word.\n")
            + excerpt[:22]
            + tail
            + excerpt[22:-1]
        )
        future += excerpt[22:]
    lengths = ids.new_tensor([len(c) for c in chunks])
    end = lengths.cumsum(0)
    tokens = ids.new_tensor([[t for c in chunks for t in c]])
    start = torch.repeat_interleave(end - lengths, lengths, output_size=tokens.size(1))
    idx = torch.arange(tokens.size(1), device=ids.device)
    pos = idx + n - start
    local = (start[:, None] == start[None, :]) & (idx[None, :] <= idx[:, None])
    mask = torch.nn.functional.pad(local, (n, 0), value=True)
    keep = torch.cat(
        [
            end[:8] - 1,
            (end[8:, None] - 12 + torch.arange(12, device=ids.device)[None]).flatten(),
        ]
    )
    return tokens, pos[None], mask[None, None], keep, idx + n, ids.new_tensor(future)


def forecast(model, layers, inputs):
    tokens, pos, mask, keep, cache_pos, _ = inputs
    cache = DynamicCache.from_legacy_cache([p[:2] for p in layers])
    out = model(
        input_ids=tokens,
        position_ids=pos,
        cache_position=cache_pos,
        attention_mask={"full_attention": mask},
        past_key_values=cache,
        use_cache=True,
        output_hidden_states=True,
        logits_to_keep=keep,
    )
    states = torch.stack([t[0, keep] for t in out.hidden_states[8::4]]).float()
    return out.logits[0].float().log_softmax(-1), torch.nn.functional.normalize(
        states, dim=-1
    )


def signals(ref, trial, tokens):
    original, s = ref
    prediction, h = trial
    kl = (original.exp() * (original - prediction)).sum(-1).clamp_min(0).log1p()
    regret = (
        original.amax(1)
        - original.gather(1, prediction.argmax(1, keepdim=True)).flatten()
    )
    drift = (h - s).square().sum(2).clamp_min(1.0e-6)
    js = 0.5 * (original.exp() - prediction.exp()).abs().sum(-1)
    a = kl + 0.1 * regret.log1p()
    copy = -prediction[8:].gather(1, tokens[:, None]).flatten().clamp_min(-8)
    vals = torch.stack(
        [
            a[:4].mean(),
            a[4:8].mean(),
            a[8:].mean(),
            drift[:4].mean(),
            drift[4:].mean(),
            js.mean(),
            copy.mean(),
            (prediction.argmax(1) != original.argmax(1)).float().mean(),
        ]
    )
    return vals


def choices(metrics):
    # Use only generic probes. Normalize each metric by its own average across reconstructions.
    x = metrics / metrics.mean(0).clamp_min(1.0e-6)
    measures = [
        x[:, :3].mean(1),
        x[:, 3:5].mean(1),
        x[:, 6],
        x[:, 2],
        x[:, 1],
        x[:, :6].mean(1),
    ]
    return torch.stack(measures).argmin(1)


@torch.inference_mode()
def run():
    model, tok = load()
    old = predecessor(model, tok)
    obj = codec(model, tok)
    rows = []
    for tag, i, ids in items("delay", 15):
        start = f.seconds()
        torch.cuda.reset_peak_memory_stats()
        row = scores_row(tag, i, ids)
        _, kv, q = f.prefill(model, ids, 32)
        probes = challenges(obj, ids)
        target = forecast(model, kv, probes)
        a = {}
        for name, layers, b in variants(old, obj, kv, q, ids, row):
            result = forecast(model, layers, probes)
            a[name] = signals(target, result, probes[-1])
            del layers, result
        y = torch.stack(list(a.values()))
        ix = choices(y).tolist()
        assert y.isfinite().all()
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        elapsed = round(f.seconds() - start, 3)
        print(tag, i, ids.numel(), elapsed, peak, flush=True)
        rows.append(
            {
                "tag": tag,
                "ix": i,
                "n": ids.numel(),
                "elapsed": elapsed,
                "peak": peak,
                "names": list(a),
                "measure": y.tolist(),
                "index": ix,
            }
        )
        del target, kv, q, row
    loc(f.job, f.shard).write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        from route_report import summarize

        summarize(sys.argv[1])
