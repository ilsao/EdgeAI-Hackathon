"""Pair actual four-token RACE answers and full LongBench dev generations."""

import json
import sys

import choice_dev
import splits
import torch
from detail_dev import HERE, f, items, load, loc, scores_row, size
from direct193 import realize
from mc import DATA
from rescue import install, recover_prefix
from shared185 import OLD
from transformers import DynamicCache


def contrast(model, kv, ids, first):
    # A short-context prediction estimates the contribution from the tail alone.
    top, idx = first.topk(2)
    gap = top[0] - top[1]
    if float(gap) > 1.5:
        return None
    n = ids.numel()
    width = min(n - 4, 256)
    pos = torch.arange(n - width, n, device=ids.device)
    causal = torch.nn.functional.pad(pos[None, :] <= pos[:, None], (4, 0), value=True)
    past = [(k[:, :, :4].contiguous(), v[:, :, :4].contiguous()) for k, v in kv]
    out = model(
        input_ids=ids[:, -width:],
        attention_mask={"full_attention": causal[None, None]},
        position_ids=pos[None],
        cache_position=pos,
        past_key_values=DynamicCache.from_legacy_cache(past),
        use_cache=True,
        logits_to_keep=1,
    )
    z = out.logits[0, 0, idx].float()
    if gap < 0.25 * (z[0] - z[1]).clamp(-4.0, 4.0):
        return int(idx[1])
    return None


def compare_packets(obj, kv, q, ids):
    g = obj.finalize.__globals__
    prior = g["choose_direct"]
    observed = {}

    def compare(model, rec, full, obs, pair, teacher, count, ops):
        alternative = contrast(model, kv, ids, teacher[1])
        if alternative is None:
            return prior(model, rec, full, obs, pair, teacher, count, ops)

        def capture(ranked, result, best, ref):
            for loss, block, logp in ranked:
                if int(logp.argmax()) == alternative:
                    observed["block"] = g["block_pack"](block)
                    break

        choice_dev.save = capture
        try:
            block, best = choice_dev.choose_direct(
                model, rec, full, obs, pair, teacher, count, ops
            )
            return recover_prefix(
                model,
                rec,
                full,
                pair[0],
                pair[1].tolist(),
                block,
                best,
                count,
                teacher[0],
            )
        finally:
            choice_dev.save = None

    g["choose_direct"] = compare
    try:
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": ids.numel()})
    finally:
        g["choose_direct"] = prior
    other = (packet[0], observed["block"], True) if "block" in observed else None
    return packet, other


def examples(rows):
    for i in range(f.shard, 240, 16):
        prefix = torch.load(DATA / f"prefix{i}.pt", weights_only=True)
        for j, (s, _) in enumerate(torch.load(DATA / f"dev{i}.pt", weights_only=True)):
            yield "race", i, j, torch.cat([prefix, torch.tensor(s)])[None].cuda(), 4
    for tag, i, ids in items("direct", 15):
        assert rows[i]["length"] == ids.numel()
        yield tag, i, 0, ids, rows[i]["limit"]


@torch.inference_mode()
def run():
    model, tok = load()
    obj = f.codec(OLD.parent / "sentry192/compress.py", 1, model, tok)
    install(obj)
    g = obj.finalize.__globals__
    for k in ("exact_step", "design", "feedback", "sweep", "cascades", "replay_prefix"):
        setattr(choice_dev, k, g[k])
    rows = splits.fixed_batch("dev")
    reports = []
    for tag, ix, j, ids, limit in examples(rows):
        start = f.seconds()
        n = ids.numel()
        if tag == "prompt":
            row = scores_row(tag, ix, ids)
            obj.importance = lambda *args, row=row: row["scores"].cuda()
        _, kv, q = f.prefill(model, ids, 32)
        packet, alternative = compare_packets(obj, kv, q, ids)
        assert not f.hooks(model)
        rec = obj.decompress(packet)
        y = realize(model, rec, ids, limit)
        alt = y
        del rec
        if alternative is not None:
            assert size(alternative) * 1851 <= 1474560 * n
            rec = obj.decompress(alternative)
            alt = realize(model, rec, ids, limit)
            del rec
        t = realize(model, kv, ids, limit if tag == "race" else min(limit, 96))
        entry = {
            "tag": tag,
            "ix": ix,
            "j": j,
            "n": n,
            "changed": int(alternative is not None),
            "diff": int(y != alt),
            "cost": [
                size(packet),
                size(alternative if alternative is not None else packet),
            ],
            "answers": [tok.decode(a, skip_special_tokens=True) for a in (t, y, alt)],
        }
        reports.append(entry)
        print(
            tag,
            ix,
            j,
            n,
            entry["changed"],
            entry["diff"],
            round(f.seconds() - start, 2),
            flush=True,
        )
        del kv, q, packet, alternative
    del obj, g, model, tok
    ref = f.source(rows, ("answers", "all_classes"))
    from rank_dev import loc as other

    saved = json.loads(other("1025896", f.shard).read_text())
    for r in reports:
        i = r["ix"]
        words = r.pop("answers")
        if r["tag"] == "race":
            correct = torch.load(DATA / f"dev{i}.pt", weights_only=True)[r["j"]][1]
            r["score"] = [int(ans.strip().upper() == correct) for ans in words]
            r["invalid"] = [
                int(ans.strip().upper() not in ("A", "B", "C", "D")) for ans in words
            ]
        else:
            sample = rows[i]
            source = ref[sample["id"]]
            spec = {
                **sample,
                "answers": source["answers"],
                "classes": source["all_classes"],
            }
            r["id"] = sample["id"]
            assert r["id"] == saved[i]["id"]
            r["score"] = [saved[i]["base"]] + [
                float(f.score(spec, v)) for v in words[1:]
            ]
            r["prior"] = saved[i]["score"]["rescue"]
    loc(f.job, f.shard).write_text(json.dumps(reports, allow_nan=False))


def report(job):
    data = [r for i in range(16) for r in json.loads(loc(job, i).read_text())]
    out = {"job": job}
    for tag, expected in (("race", 1200), ("prompt", 240)):
        group = [r for r in data if r["tag"] == tag]
        assert len(group) == expected
        if tag == "race":
            assert len({(r["ix"], r["j"]) for r in group}) == expected
        else:
            assert len({r["id"] for r in group}) == expected
        sums = [sum(r["score"][j] for r in group) for j in range(3)]
        rec = {
            "n": len(group),
            "scores": sums,
            "performance": [100 * v / sums[0] for v in sums[1:]],
            "ratio": [
                147456 * sum(r["n"] for r in group) / sum(r["cost"][j] for r in group)
                for j in range(2)
            ],
            "better": sum(r["score"][2] > r["score"][1] for r in group),
            "worse": sum(r["score"][2] < r["score"][1] for r in group),
            "changed": sum(r["changed"] for r in group),
            "different": sum(r["diff"] for r in group),
        }
        if tag == "race":
            rec["invalid"] = [sum(r["invalid"][j] for r in group) for j in range(3)]
        else:
            rec["baseline_drift"] = sum(r["prior"] != r["score"][1] for r in group)
        out[tag] = rec
    print(out)
    (HERE / "results/contrast.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        report(sys.argv[1])
