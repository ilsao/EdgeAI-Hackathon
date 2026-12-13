"""Replay features for the same fixed development articles. Never used in validation."""

import hashlib
import sys

import torch
from panel176 import grade, items, labels, load, size
from shared185 import f, folder, predecessor


def key(tag, ix):
    return f"{f.shard}-{tag}-{ix}.pt"


def record(obj):
    capture = {}
    alloc = obj.allocate

    def save(kv, scores, side, residual, stats, budget, weight, tight):
        capture.update(
            scores=scores.cpu(),
            side=side,
            peaks=stats.cpu(),
            weight=weight,
            budget=budget,
            tight=tight,
        )
        return alloc(kv, scores, side, residual, stats, budget, weight, tight)

    obj.allocate = save
    return capture


def fingerprint(ids):
    return hashlib.sha256(ids.long().cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def run(num):
    model, tok = load()
    obj = predecessor(model, tok)
    capture = record(obj)
    for mode in ["delay", "direct"]:
        for tag, ix, ids in items(mode, num):
            if num == 15 and (folder("1024266") / key(tag, ix)).exists():
                continue
            n = ids.numel()
            torch.cuda.reset_peak_memory_stats()
            t = f.seconds()
            _, kv, q = f.prefill(model, ids, 32)
            packet = obj.compress(kv, q, {"input_ids": ids, "context_length": n})
            assert not f.hooks(model)
            rec = obj.decompress(packet)
            gold = labels(model, tok, tag, ix, kv, ids)
            ref = grade(model, tok, tag, rec, gold)
            bf = grade(model, tok, tag, kv, gold) if tag == "race" else None
            assert not capture["tight"]
            torch.save(
                {
                    **capture,
                    "tag": tag,
                    "n": n,
                    "hash": fingerprint(ids),
                    "packet": packet,
                    "fit176": ref,
                    "bf16": bf,
                },
                folder() / key(tag, ix),
            )
            print(
                tag,
                ix,
                n,
                round(capture["weight"], 3),
                round(147456 * n / size(packet), 3),
                round(f.seconds() - t, 3),
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
            del kv, q, rec, gold, packet
            capture.clear()


if __name__ == "__main__":
    run(int(sys.argv[1]))
