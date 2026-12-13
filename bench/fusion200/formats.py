"""Measure strict validity independently from label ranking. Does not change the official-style free decoding metric."""

import json
import re
import sys
from contextlib import ExitStack

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from common import generate
from fusion import replays
from narrative import DIGEST, FILE, HERE, bucket, examples, f, read, sha
from reading import PLANSHA, TRIALS, dest
from shared185 import OLD
from transformers import DynamicCache


def observe(model, tok, layers, ids, cut, limit, letters):
    cache = DynamicCache.from_legacy_cache([part[:2] for part in layers])
    with ExitStack() as stack:
        for layer, part in zip(model.model.layers, layers, strict=True):
            if len(part) == 3:
                prefix = part[2]
            else:
                prefix = torch.ones(
                    part[0].shape[:-1], dtype=torch.bool, device=ids.device
                )
            extra = ids.size(1) - cut + limit
            visible = (
                F.pad(prefix, (0, extra), value=True)
                .repeat_interleave(4, dim=1)
                .unsqueeze(2)
            )

            def mask(module, args, kw, *, visible=visible):
                past = kw["past_key_values"].get_seq_length(module.layer_idx)
                width = kw["hidden_states"].size(1)
                allowed = visible[..., : past + width]
                if width > 1:
                    allowed = allowed.expand(-1, -1, width, -1).clone()
                    allowed[..., past:] = torch.ones(
                        width, width, device=allowed.device, dtype=torch.bool
                    ).tril()
                kw["attention_mask"] = allowed
                return args, kw

            handle = layer.self_attn.register_forward_pre_hook(mask, with_kwargs=True)
            stack.callback(handle.remove)
        for start in range(cut, ids.size(1), 128):
            end = min(ids.size(1), start + 128)
            pos = torch.arange(start, end, device=ids.device)
            output = model(
                input_ids=ids[:, start:end],
                past_key_values=cache,
                use_cache=True,
                cache_position=pos,
                position_ids=pos[None],
                attention_mask={"full_attention": None},
                logits_to_keep=1,
            )
            cache = output.past_key_values
        restricted = int(output.logits[0, -1, letters].argmax())
        first = output.logits[0, -1].argmax().item()
        eos = model.generation_config.eos_token_id
        stop = set(eos if isinstance(eos, list) else [eos])
        tokens = generate(
            model, list(cache.to_legacy_cache()), first, ids.size(1), limit, stop
        )
    value = tok.decode(tokens, skip_special_tokens=True).strip()
    strict = "ABCD".index(value.upper()) if value.upper() in list("ABCD") else -1
    match = re.match(r"^\s*([A-D])(?=\W|$)", value)
    lead = "ABCD".index(match.group(1)) if match else -1
    return [strict, restricted, lead]


def score_path(job, sh):
    return bucket(job) / f"formats{sh}.json"


@torch.inference_mode()
def run(refjob):
    assert sha((HERE / "training.json").read_bytes()) == PLANSHA
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    obj = f.codec(OLD.parent / "refine198/compress.py", 1, model, tok)
    codes = [tok.encode(x, add_special_tokens=False) for x in "ABCD"]
    assert all(len(x) == 1 for x in codes)
    letters = torch.tensor(codes, device="cuda").flatten()
    records = []
    ref = read(dest(refjob, f.shard))
    for ix, (h, p, suffixes) in enumerate(examples(tok)):
        begin = f.seconds()
        ids = torch.tensor([p], device="cuda")
        n = len(p)
        _, kv, q = f.prefill(model, ids, 32)
        rec = {"doc": h, "arms": {}}
        assert h == ref[ix]["doc"]

        def judge(name, layers, rec=rec, n=n, suffixes=suffixes, ix=ix):
            z = [
                observe(
                    model,
                    tok,
                    layers,
                    torch.nn.functional.pad(torch.tensor([s], device="cuda"), (n, 0)),
                    n,
                    8,
                    letters,
                )
                for _, _, s in suffixes
            ]
            assert [r[0] for r in z] == ref[ix]["arms"][name][1]
            rec["arms"][name] = z

        judge("bf16", kv)
        for name, live, _ in replays(obj, kv, q, ids, TRIALS):
            judge(name, live)
            del live
        records.append(rec)
        print(ix, round(f.seconds() - begin, 2))
        del kv, q
    score_path(f.job, f.shard).write_text(json.dumps(records))


def report(job):
    assert (
        sha(FILE.read_bytes()) == DIGEST
        and sha((HERE / "training.json").read_bytes()) == PLANSHA
    )
    data = [r for sh in range(16) for r in read(score_path(job, sh))]
    manifest = {r["body"]: r["queries"] for r in read(HERE / "training.json")["rows"]}
    assert len({r["doc"] for r in data}) == len(data) == len(manifest)
    gold = pq.read_table(FILE, columns=["gold_label"])["gold_label"]
    y = np.array(
        [
            [
                [order.index(int(gold[i].as_py()) - 1), style]
                for i, order, style, n in manifest[r["doc"]]
            ]
            for r in data
        ]
    )
    pred = {k: np.array([r["arms"][k] for r in data]) for k in ("bf16", *TRIALS)}
    ref = read(HERE / "results/reading.json")
    result = {"job": job, "summary": {}}
    for k, z in pred.items():
        counts = {}
        for u, metric in enumerate(("strict", "restricted", "leading")):
            values = z[:, :, u]
            correct = values == y[:, :, 0]
            invalid = values < 0
            counts[metric] = {
                "correct": int(correct.sum()),
                "invalid": int(invalid.sum()),
                "by_style": [
                    {
                        "n": int((y[:, :, 1] == s).sum()),
                        "correct": int((correct & (y[:, :, 1] == s)).sum()),
                        "invalid": int((invalid & (y[:, :, 1] == s)).sum()),
                    }
                    for s in (0, 1)
                ],
                "agree": int(((values == pred["bf16"][:, :, u]) & ~invalid).sum()),
            }
        assert counts["strict"]["correct"] == ref["arms"][k]["correct"]
        result["summary"][k] = counts
        print(k, counts)
    (HERE / "results/formats.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        run(sys.argv[2])
    else:
        report(sys.argv[2])
