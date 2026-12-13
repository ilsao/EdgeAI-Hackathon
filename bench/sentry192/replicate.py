"""Cross-check independent quote locations on the same fixed development split."""

import json
import sys

import torch
from fd import codec, f, items, load, predecessor, scores_row
from probe_select import loc
from transfer_dev import variants
from transformers import DynamicCache


def quotes(obj, ids, groups):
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
    prompt = enc("\n\nContinue this quote from the text, word for word.\n")
    chunks = []
    for group in groups:
        for j in range(6):
            # Disjoint subintervals from each sixth. Use only positions and prefix length.
            offset = ((j * 3 + group * 5) % 7 + 1) / 8
            start = int((j + offset) * n / 6)
            clip = seq[start : start + 33]
            chunks.append(prompt + clip[:22] + tail + clip[22:])
    length = len(chunks[0])
    tokens = ids.new_tensor(chunks).reshape(1, -1)
    index = torch.arange(tokens.size(1), device=ids.device)
    local = (index[:, None] // length == index[None, :] // length) & (
        index[None, :] <= index[:, None]
    )
    mask = torch.nn.functional.pad(local, (n, 0), value=True)
    keep = index.view(-1, length)[:, -12:].flatten()
    return tokens, (index % length + n)[None], mask[None, None], keep, index + n


def query_logits(model, layers, inputs):
    tokens, pos, mask, keep, cache_pos = inputs
    cache = DynamicCache.from_legacy_cache([p[:2] for p in layers])
    out = model(
        input_ids=tokens,
        position_ids=pos,
        cache_position=cache_pos,
        attention_mask={"full_attention": mask},
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=keep,
    )
    return out.logits[0].float().log_softmax(-1)


def quote_loss(original, prediction):
    kl = (original.exp() * (original - prediction)).sum(-1).clamp_min(0).log1p()
    regret = (
        original.amax(1)
        - original.gather(1, prediction.argmax(1, keepdim=True)).flatten()
    )
    a = kl + 0.1 * regret.log1p()
    return a.view(-1, 6, 12).mean(2)


def rank_methods(x):
    means = x.mean(2)
    relative = x / x.mean(0, keepdim=True).clamp_min(1.0e-5)
    risk = means.mean(1)
    robust = relative.clamp_max(3.0).mean((1, 2))
    # A shrinkage decision requires a relative win over wide across diverse quotes.
    safe = torch.where(robust < robust[1] * 0.97, robust, robust[1] + 0.1)
    safe[1] = robust[1]
    return torch.cat(
        [means.argmin(0), torch.stack([risk.argmin(), robust.argmin(), safe.argmin()])]
    )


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
        probes = [quotes(obj, ids, [0, 1]), quotes(obj, ids, [2, 3])]
        targets = [query_logits(model, kv, p) for p in probes]
        a = {}
        for name, layers, _ in variants(old, obj, kv, q, ids, row):
            a[name] = torch.cat(
                [
                    quote_loss(y, query_logits(model, layers, p))
                    for y, p in zip(targets, probes)
                ]
            )
            del layers
        y = torch.stack(list(a.values()))
        ix = rank_methods(y).tolist()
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
        del targets, kv, q, row
    loc(f.job, f.shard).write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        from replica_report import summarize

        summarize(sys.argv[1])
