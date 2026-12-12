"""Screen decoder-only changes on the fixed development cohort.

A shared packet and simultaneous greedy decoding amortize cost. Use the
standalone evaluator, with one case per forward, for any reported validation.
"""

import json
import os
import sys

import torch
from splits import configure, f, here, prepare
from transformers import DynamicCache

sys.path.insert(0, str(here.parent / "broad"))
from adapter import candidate, expanded
from blend import calibrated, components


def weights(folder, epoch=-1):
    return (
        torch.stack(
            [
                torch.load(folder / f"{i}.pt", weights_only=True)[epoch]
                for i in range(16)
            ]
        )
        .mean(0)
        .cuda()
    )


def answers(model, tok, caches, request, n, limit):
    batch = len(caches)
    cache = DynamicCache.from_legacy_cache(
        [
            tuple(torch.cat([layers[i][j] for layers in caches]) for j in (0, 1))
            for i in range(36)
        ]
    )
    caches.clear()
    req = request[None].cuda().expand(batch, -1)
    for start in range(0, req.size(1), 128):
        block = req[:, start : start + 128]
        pos = torch.arange(n, n + block.size(1), device="cuda")
        output = model(
            input_ids=block,
            past_key_values=cache,
            use_cache=True,
            cache_position=pos,
            position_ids=pos[None],
            logits_to_keep=1,
        )
        n += block.size(1)
    stop = model.generation_config.eos_token_id
    stop = set(stop if isinstance(stop, list) else [stop])
    sequences = [[] for _ in range(batch)]
    done = [False] * batch
    for step in range(limit):
        tokens = output.logits[:, -1].argmax(-1)
        for i, t in enumerate(tokens.tolist()):
            if not done[i]:
                sequences[i].append(t)
            if t in stop:
                done[i] = True
        if all(done) or step + 1 == limit:
            break
        pos = torch.tensor([n], device="cuda")
        output = model(
            input_ids=tokens[:, None],
            past_key_values=cache,
            use_cache=True,
            cache_position=pos,
            position_ids=pos[None],
            attention_mask={"full_attention": None},
            logits_to_keep=1,
        )
        n += 1
    return tok.batch_decode(sequences, skip_special_tokens=True)


@torch.inference_mode()
def decode(names):
    model, tok = f.load_model(), f.tokenizer()
    base = f.codec(f.ROOT / "highrate/submissions/broad/compress.py", 1, None, None)
    prior = torch.load(f.submission / "assets.pt", weights_only=True)["blend"].cuda()
    w = weights(f.WORK / "fixed" / "1019194")
    for index, r in enumerate(f.batch()):
        packet = torch.load(f.tmp / f"packet{index}", weights_only=True)
        unadjusted = base.decompress(packet)
        features = list(expanded(components(base, packet, unadjusted)))
        caches = []
        for key in names:
            if key.startswith("a"):
                caches.append(
                    candidate(features, unadjusted, w * float(key[1:]), prior)
                )
            elif key.startswith("p"):
                caches.append(
                    calibrated(
                        (v[:5] for v in features), unadjusted, prior * float(key[1:])
                    )
                )
            else:
                raise ValueError(key)
        del features, unadjusted, packet
        # Only read the suffix once all reconstructions are complete.
        request, limit = torch.load(f.tmp / f"suffix{index}", weights_only=True)
        if os.getenv("SINGLE"):
            # The prompt prefix is never read by complete_batched, only its length is needed.
            n = r["cut"]
            ids = torch.nn.functional.pad(request[None].cuda(), (n, 0))
            responses = [
                f.complete_batched(model, tok, seq, ids, n, limit) for seq in caches
            ]
            caches.clear()
        else:
            responses = answers(model, tok, caches, request, r["cut"], limit)
        assert not f.hooks(model)
        (f.tmp / f"answer{index}").write_text(
            json.dumps(dict(zip(names, responses, strict=True)))
        )
        print("decoded", index)


def grade(names):
    rows = f.batch()
    labels = f.source(rows, ("answers", "all_classes"))
    refs = json.loads((f.store / "1019141" / f"{f.shard}.json").read_text())
    for i, (r, old) in enumerate(zip(rows, refs, strict=True)):
        assert r["id"] == old["id"] and r["suffix_hash"] == old["suffix_hash"]
        x = labels[r["id"]]
        ref = dict(**r, answers=x["answers"], classes=x["all_classes"])
        meta = json.loads((f.tmp / f"meta{i}").read_text())
        assert meta["size"] == old["size"]
        responses = json.loads((f.tmp / f"answer{i}").read_text())
        metrics = {k: f.score(ref, responses[k]) for k in names}
        r.update(
            mode="single" if os.getenv("SINGLE") else "batch",
            base=old["base"],
            reference=old["pred"],
            pred=metrics,
            raw=meta["raw"],
            size=meta["size"],
        )
    (f.store / f.job).mkdir(exist_ok=True, parents=True)
    (f.store / f.job / f"{f.shard}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    phase, split, *names = sys.argv[1:]
    assert split == "dev" and f.profile == "blend"
    configure(split)
    if phase == "prepare":
        prepare(split)
    if phase == "encode":
        f.compute(True)
    if phase == "decode":
        decode(names)
    if phase == "grade":
        grade(names)
