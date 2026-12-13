"""End-to-end development scoring. Use only the fixed LongBench development split."""

import json
import sys

import splits
import torch
from continuation import complete_batched
from full185 import run_delay
from panel176 import items, load
from shared185 import f, folder, predecessor
from trade185 import HERE, codec, scores_row
from wide185 import measure_long


def score_group(model, tok, tag, ids, suffix, limit, layers):
    if tag == "prompt":
        n = ids.numel() - 1
        layers = [tuple(x[:, :, :n] for x in pair) for pair in layers]
        combined = ids
    else:
        n = ids.numel()
        combined = torch.cat([ids, suffix[None].cuda()], dim=1)
    return complete_batched(model, tok, layers, combined, n, limit)


@torch.inference_mode()
def run():
    model, tok = load()
    old = predecessor(model, tok)
    obj = codec(model, tok)
    g = obj.finalize.__globals__
    original = g["measure"]
    rows = splits.fixed_batch("dev")
    output = []
    for mode in ("delay", "direct"):
        for tag, ix, ids in items(mode, 15):
            if tag == "race":
                continue
            start = f.seconds()
            sample = rows[ix]
            n = ids.numel()
            row = scores_row(tag, ix, ids)
            assert sample["cut" if tag == "delayed" else "length"] == n
            assert (row["weight"] >= 0.5) == (tag == "prompt")
            _, kv, q = f.prefill(model, ids, 32)
            texts = {}
            if tag == "delayed":
                blocks = {"fit176": row["packet"]}
                for name, layers, packet in run_delay(old, obj, kv, q, ids, row):
                    if name in ("balanced_two", "peak", "broad"):
                        blocks["lift185" if name == "balanced_two" else name] = packet
                    del layers, packet
                del kv, q
                s, limit = torch.load(f.tmp / f"suffix{ix}", weights_only=True)
                for name, packet in blocks.items():
                    if name == "fit176":
                        layers = old.decompress(packet)
                    else:
                        from online185 import apply_patch

                        rec = obj.recover(obj.inner_packet(packet))
                        layers = (
                            g["compact_add"](rec, packet[1])
                            if name == "lift185"
                            else apply_patch(rec, packet[1])
                        )
                        del rec
                    texts[name] = score_group(model, tok, tag, ids, s, limit, layers)
                    del layers
            else:
                obj.importance = lambda *args, row=row: row["scores"].cuda()
                for name, measure in (
                    ("fit176", None),
                    ("lift185", original),
                    ("long", measure_long),
                ):
                    g["measure"] = measure
                    if name == "fit176":
                        layers = old.decompress(row["packet"])
                    else:
                        packet = obj.compress(
                            kv, q, {"input_ids": ids, "context_length": n}
                        )
                        layers = obj.decompress(packet)
                    texts[name] = score_group(
                        model, tok, tag, ids, None, sample["limit"], layers
                    )
                    del layers
                g["measure"] = original
                del kv, q
            print(tag, ix, n, round(f.seconds() - start, 2), flush=True)
            assert not f.hooks(model)
            output.append({"id": sample["id"], "n": n, "mode": tag, "texts": texts})
            del row
    # Reference answers enter only here, after the codecs and model have finished.
    del model, tok, obj, old
    answer = f.source(rows, ("answers", "all_classes"))
    previous = {
        (x["id"], x["mode"]): x
        for x in json.loads(
            (f.WORK / "rate174/1021737" / f"{f.shard}.json").read_bytes()
        )
    }
    names = {r["id"]: r for r in rows}
    for item in output:
        key = item["id"]
        source = answer[key]
        spec = {
            **names[key],
            "answers": source["answers"],
            "classes": source["all_classes"],
        }
        reference = previous[key, item["mode"]]
        assert item["n"] == reference["n"] and reference["task"] == spec["task"]
        item["base"] = reference["base"]["lb"]
        item["score"] = {
            k: float(f.score(spec, s)) for k, s in item.pop("texts").items()
        }
    (folder() / f"real-{f.shard}.json").write_text(json.dumps(output, allow_nan=False))


def report(ids):
    jobs = ids.split(",")
    rows = [
        r
        for i in range(16)
        for r in json.loads((folder(jobs[i // 8]) / f"real-{i}.json").read_bytes())
    ]
    summary = {"jobs": jobs, "bf16": "1021737"}
    for mode in ("prompt", "delayed"):
        group = [r for r in rows if r["mode"] == mode]
        assert len(group) == len({r["id"] for r in group}) == 240
        base = sum(r["base"] for r in group)
        summary[mode] = {
            "base": base,
            "n": len(group),
            "performance": {
                k: 100 * sum(r["score"][k] for r in group) / base
                for k in group[0]["score"]
            },
        }
    print(summary)
    (HERE / "real.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) > 2:
        report(sys.argv[2])
    else:
        run()
