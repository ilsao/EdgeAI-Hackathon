"""Compare the portable codec with standalone development calculations."""

import json

import head_dev
import matched
import torch
from augment import variants as augmented
from detail_dev import loc as detail_loc
from fd import codec, f, items, load, predecessor, scores_row, size
from make import HERE, SUB, digest
from mc import DATA
from multi_dev import multi_contrast
from replay_dev import loc
from trial176 import equal


def verification_inputs(cfg):
    cases = list(items("delay", 1)) + list(items("direct", 2))
    # Trigger contrast without selecting on the dev answer score.
    if cfg["multi"]:
        r = next(
            r
            for sh in range(16)
            for r in json.loads(loc(cfg["multi_job"], sh).read_text())
            if r["tag"] == "race" and r["changed"] and r["used_after"]
        )
    else:
        r = next(
            r
            for sh in range(16)
            for r in json.loads(detail_loc("1025978", sh).read_text())
            if r["tag"] == "race" and r["changed"]
        )
    i = r["ix"]
    prefix = torch.load(DATA / f"prefix{i}.pt", weights_only=True)
    suffix = torch.load(DATA / f"dev{i}.pt", weights_only=True)[r["j"]][0]
    cases.append(("choice", i, torch.cat([prefix, torch.tensor(suffix)])[None].cuda()))
    if cfg["head"]:
        pair = next(
            (i, ids)
            for (_, i, ids), item in zip(
                items("direct", 15),
                json.loads(loc(cfg["head_job"], f.shard).read_text()),
                strict=True,
            )
            if item["improved"]
        )
        cases.append(("prompt", *pair))
    return cases


def direct(other, cfg, kv, q, ids, info):
    g = other.finalize.__globals__
    if cfg["multi"]:
        g["contrast"] = multi_contrast
    extra = {}
    if cfg["head"]:
        head_dev.gradient_layers = matched.gradient_layers
        head_dev.add_delta = g["add_delta"]
        head_dev.replay_prefix = g["replay_prefix"]
        original = g["choose_direct"]

        def call(model, rec, full, obs, pair, teacher, count, ops, alternative):
            chosen, best = original(
                model, rec, full, obs, pair, teacher, count, ops, alternative
            )
            if alternative is None:
                extra["offset"] = head_dev.head_refine(
                    model, rec, pair, teacher[0], chosen, best
                )
            return chosen, best

        g["choose_direct"] = call
    base = other.compress(kv, q, info)
    expected = other.decompress(base)
    if extra.get("offset") is not None:
        expected = head_dev.head_apply(expected, extra["offset"])
        base = (*base, extra["offset"])
    return base, expected


@torch.inference_mode()
def run():
    name = "replay195"
    lock = json.loads((HERE / (name + ".json")).read_bytes())
    assert all(digest(SUB / name / k) == v for k, v in lock.items())
    cfg = json.loads((HERE / "release.json").read_bytes())
    assert cfg["delayed"] == "equal"
    variants = augmented
    model, tok = load()
    path = SUB / name / "compress.py"
    enc = f.codec(path, 1, model, tok)
    dec = f.codec(path, 1, None, None)
    old = predecessor(model, tok)
    ref = codec(model, tok)
    checks = []
    for tag, i, ids in verification_inputs(cfg):
        n = ids.numel()
        _, kv, q = f.prefill(model, ids, 32)
        row = scores_row(tag, i, ids) if tag != "choice" else None
        info = {"input_ids": ids, "context_length": n}
        packet = enc.compress(kv, q, info)
        if tag in ("prompt", "choice"):
            other = f.codec(SUB / "detail194/compress.py", 1, model, tok)
            if tag == "prompt":
                other.importance = lambda *_, row=row: row["scores"].cuda()
            baseline, expected = direct(other, cfg, kv, q, ids, info)
            assert equal(enc.inner_packet(packet), other.inner_packet(baseline))
            assert equal(packet[1:], baseline[1:])
            del other
        else:
            assert not packet[2]
            for k, expected, _b in variants(old, ref, kv, q, ids, row):
                if k == cfg["delayed"]:
                    break
                del expected
            assert k == cfg["delayed"]
        del kv, q
        output = dec.decompress(packet)
        check = {
            "tag": tag,
            "n": n,
            "direct": packet[2],
            "extra": len(packet) == 4,
            "ratio": n * 147456 / size(packet),
            "equal": equal(expected, output),
        }
        if not check["equal"]:
            check["different_elements"] = sum(
                int((a != b).sum())
                for u, v in zip(expected, output)
                for a, b in zip(u, v)
            )
        checks.append(check)
        print(check)
        del output, expected, packet
        assert not f.hooks(model)
        assert all(p.grad is None for p in model.parameters())
    (HERE / "results/parity.json").write_text(
        json.dumps({"job": f.job, "lock": lock, "cases": checks}, indent=2) + "\n"
    )
    assert len(checks) == 5 + int(cfg["head"]) and all(r["equal"] for r in checks)


if __name__ == "__main__":
    run()
