"""Unlabeled leave-context probes to select a residual at compression time."""

import sys

import torch
from ans185 import wire185
from broad176 import broad_basis, fit_broad
from pair176 import pair_apply, pair_delta
from panel176 import size
from pilot185 import trial
from probes import queries
from shared185 import f
from smoke185 import setup
from study185 import fallback_weight, pair_options
from transformers import DynamicCache
from wire176 import add_delta


def challenges(obj, ids):
    tok = obj.tok

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    tail = tok.apply_chat_template(
        [{"role": "user", "content": "PASSAGE"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split("PASSAGE")[1]
    x = ids.flatten().tolist()

    def clip(f, n):
        i = int(len(x) * f)
        return x[i : i + n]

    chunks = [
        encode(
            "\n\nPlease summarize the major points of the preceding material." + tail
        ),
        encode("\n\n請根據以上的資料整理成三項要點。" + tail),
        encode(
            "\n\nBased on the information above, which option is most accurate? Answer only A, B, C or D."
        )
        + [
            t
            for s, p in zip("ABCD", [0.06, 0.79, 0.24, 0.54])
            for t in (encode("\n" + s + ". ") + clip(p, 12))
        ]
        + encode(tail),
        encode("\n\nWho is the subject of this passage? Give the full name only.\n")
        + clip(0.31, 22)
        + encode(tail),
        encode("\n\nIdentify the following term in context.\n")
        + clip(0.93, 12)
        + encode(tail),
        encode("\n\nWhat comes immediately after this passage?\n")
        + clip(0.72, 21)
        + encode(tail),
    ]
    for p in [0.09, 0.42, 0.59, 0.85]:
        chunks.append(
            encode("\n\nContinue the quotation verbatim.\n")
            + clip(p, 19)
            + encode(tail)
            + clip(p, 33)[19:]
        )
    lengths = ids.new_tensor([len(c) for c in chunks])
    end = lengths.cumsum(0)
    tokens = ids.new_tensor([[t for c in chunks for t in c]])
    each = torch.repeat_interleave(end - lengths, lengths, output_size=tokens.size(1))
    n = ids.numel()
    idx = torch.arange(tokens.size(1), device=ids.device)
    pos = idx + n - each
    mask = (each[:, None] == each[None, :]) & (idx[None, :] <= idx[:, None])
    mask = torch.nn.functional.pad(mask, (n, 0), value=True)
    keep = torch.cat(
        [
            end[:6] - 1,
            (
                end[6:, None] - 1 - torch.arange(14, device=ids.device)[None, :]
            ).flatten(),
        ]
    )
    return tokens, pos[None], mask[None, None], keep, idx + n


def reflect(model, layers, inputs):
    tokens, pos, mask, keep, cache_pos = inputs
    cache = DynamicCache.from_legacy_cache([pair[:2] for pair in layers])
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


def compare_surrogate(ref, z):
    kl = (ref.exp() * (ref - z)).sum(-1).clamp_min(0)
    disagree = (ref.argmax(-1) != z.argmax(-1)).float()
    val = kl.log1p() + 0.07 * disagree
    return float(val[:6].mean()), float(val[6:].mean())


def apply_patch(rec, block):
    if block is None:
        return rec
    if block[0].ndim == 1:
        return pair_apply([(k.clone(), v.clone(), m) for k, v, m in rec], block, 1.0)
    return add_delta([(k, v.clone(), m) for k, v, m in rec], block)


def shortlist(obj, kv, ids, rec, count, probe):
    inputs = challenges(obj, ids)
    target = reflect(obj.model, kv, inputs)
    options = pair_options(rec, kv, probe)
    basis = broad_basis(rec, kv, probe, count)
    results = []
    for block in (
        None,
        pair_delta(rec, kv, options["error"], count),
        pair_delta(rec, kv, options["balanced"], count),
        fit_broad(basis, 0.04, 0.55),
        fit_broad(basis, 0.008, 0.4),
    ):
        a, b = compare_surrogate(
            target, reflect(obj.model, apply_patch(rec, block), inputs)
        )
        results.append((a, b, block))
    return results


def variants(obj, kit, kv, q, ids, rec, row):
    data = obj.inner_packet(row["packet"])
    wire = wire185(obj, data)
    n = ids.numel()
    count = fallback_weight(n, wire)
    if count < 3:
        from budget185 import alt, context

        data, _, _ = alt(obj, kv, ids, row, context(obj, kv, q, ids, row), 16, -46 * n)
        rec = obj.recover(data)
        wire = wire185(obj, data)
        count = fallback_weight(n, wire)
    assert count > 0
    t = f.seconds()
    choices = shortlist(obj, kv, ids, rec, count, queries(obj, kv, ids))
    elapsed = f.seconds() - t
    for tag, coef, only in [
        ("teacher", 1, 5),
        ("verbatim", 0, 5),
        ("blend", 0.5, 5),
        ("pair", 0.5, 3),
        ("broad", 0.5, 2),
    ]:
        group = choices[:only] if tag != "broad" else [choices[0], *choices[3:]]
        a, b, block = min(group, key=lambda r: r[0] * coef + r[1] * (1 - coef))
        cost = size((wire, block, False))
        assert cost * 1851 <= 1474560 * n
        yield (
            tag,
            apply_patch(rec, block),
            cost,
            {"time": elapsed, "a": a, "b": b, "none": int(block is None)},
        )


if __name__ == "__main__":
    trial(sys.argv[1], sys.argv[2], int(sys.argv[3]), "delay", variants, setup)
