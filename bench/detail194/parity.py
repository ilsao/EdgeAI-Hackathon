"""Compare the portable codec with standalone development calculations."""

import json

import choice_dev
import torch
from augment import variants as augmented
from cloze_dev import variants as span
from contrast_dev import compare_packets
from detail_dev import loc
from fd import codec, f, items, load, predecessor, scores_row, size
from lattice_dev import variants as lattice
from make import HERE, SUB, digest
from mc import DATA
from rescue import install
from trial176 import equal


def verification_inputs(cfg):
    cases = list(items("delay", 1)) + list(items("direct", 2))
    if cfg["contrast"]:
        # Test one eligible branch without consulting its correctness.
        r = next(
            r
            for sh in range(16)
            for r in json.loads(loc(cfg["run"], sh).read_text())
            if r["tag"] == "race" and r["changed"]
        )
        i = r["ix"]
        prefix = torch.load(DATA / f"prefix{i}.pt", weights_only=True)
        suffix = torch.load(DATA / f"dev{i}.pt", weights_only=True)[r["j"]][0]
        cases.append(
            ("choice", i, torch.cat([prefix, torch.tensor(suffix)])[None].cuda())
        )
    return cases


@torch.inference_mode()
def run():
    name = "detail194"
    lock = json.loads((HERE / (name + ".json")).read_bytes())
    assert all(digest(SUB / name / k) == v for k, v in lock.items())
    cfg = json.loads((HERE / "release.json").read_bytes())
    variants = (
        augmented
        if cfg["delayed"] == "equal"
        else (span if cfg["delayed"] in ("union", "span", "fixed") else lattice)
    )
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
            other = f.codec(SUB / "sentry192/compress.py", 1, model, tok)
            install(other)
            if tag == "prompt":
                other.importance = lambda *_, row=row: row["scores"].cuda()
            if cfg["contrast"]:
                for k in (
                    "exact_step",
                    "design",
                    "feedback",
                    "sweep",
                    "cascades",
                    "replay_prefix",
                ):
                    setattr(choice_dev, k, other.finalize.__globals__[k])
                base, alt = compare_packets(other, kv, q, ids)
                if tag == "choice":
                    assert alt is not None
                baseline = base if alt is None else alt
            else:
                baseline = other.compress(kv, q, info)
            assert equal(enc.inner_packet(packet), other.inner_packet(baseline))
            assert equal(packet[1:], baseline[1:])
            expected = other.decompress(baseline)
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
    (HERE / "results/parity.json").write_text(
        json.dumps({"job": f.job, "lock": lock, "cases": checks}, indent=2) + "\n"
    )
    assert len(checks) == 4 + int(cfg["contrast"]) and all(r["equal"] for r in checks)


if __name__ == "__main__":
    run()
