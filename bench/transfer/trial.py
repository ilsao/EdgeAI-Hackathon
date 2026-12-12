"""Calibration generator, isolated sender, fresh receiver and independent scoring."""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import ROOT, WORK, load_model, prefill, tokenizer
from evaluate import codec, seconds
from prompt_audit import complete
from razor_stack_masks import complete_masked

TMP = Path(os.environ["SCRATCH_EVAL"])
JOB = os.environ["SLURM_ARRAY_JOB_ID"]
OUT = WORK / "transfer" / JOB
SHARD = int(os.environ["SLURM_ARRAY_TASK_ID"])
SHARDS = int(os.environ["SLURM_ARRAY_TASK_COUNT"])
phase, *methods = sys.argv[1:]
seed = int(os.getenv("SEED", "613771"))
count = int(os.getenv("COUNT", "32"))

ADJUST = ("blend", "boost", "norm", "strong", "smooth")


def engine(method, model, tok):
    if method == "global":
        from types import MethodType

        sys.path.insert(0, str(HERE.parent / "distill"))
        from global_replay import importance

        obj = engine("distill", model, tok)
        obj.importance = MethodType(importance, obj)
        return obj
    if method.startswith(("v2", "v3", "v4")):
        from select_model import build

        obj = engine("transfer", model, tok)
        tensors, cfg = build(method)
        obj.params = {k: x.cuda() for k, x in tensors.items()}
        obj.groups = tuple(cfg["groups"])
        obj.gain = tuple(cfg["gain"])
        obj.digits = cfg["digits"]
        obj.priority = cfg["priority"]
        obj.feature = cfg["feature"]
        return obj
    if method in ADJUST:
        return engine("ref178n", model, tok)
    if method in ("ek", "ev", "exact", "fullpq"):
        return engine("ref178", model, tok)
    if method.startswith("ref"):
        obj = codec(
            ROOT / "highrate/submissions/agnostic100/compress.py", 1, model, tok
        )
        obj.ratio = float(method[3:].rstrip("n"))
        if method.endswith("n"):
            obj.digits = 1.0
        return obj
    return codec(ROOT / "highrate/submissions" / method / "compress.py", 1, model, tok)


def prepare():
    if "PROSE_JOB" in os.environ:
        from prose import make
    else:
        from synthetic import make
    tok = tokenizer()
    prefixes = []
    for index in range(SHARD, count, SHARDS):
        if index >= 32 and os.getenv("MIXED"):
            from synthetic import make as dense

            ids, probes = dense(tok, index - 32, seed)
        else:
            ids, probes = make(tok, index, seed)
        prefixes.append(torch.tensor(ids))
        torch.save([q for q, _ in probes], TMP / f"queries-{index}")
        (TMP / f"labels-{index}").write_text(json.dumps([a for _, a in probes]))
    torch.save(prefixes, TMP / "prefixes")


def encode(model, tok, prefixes):
    codecs = {m: engine(m, model, tok) for m in methods}
    for i, prefix in enumerate(prefixes):
        index = i * SHARDS + SHARD
        ids = prefix[None].cuda()
        info = {"input_ids": ids, "context_length": len(prefix)}
        torch.cuda.reset_peak_memory_stats()
        start = seconds()
        _, kv, q = prefill(model, ids, 32)
        entry = {
            "id": index,
            "seed": seed,
            "length": len(prefix),
            "pref": seconds() - start,
            "raw": sum(t.nbytes for p in kv for t in p),
            "arms": {},
            "sha": hashlib.sha256(prefix.numpy().tobytes()).hexdigest(),
        }
        shared = None
        feat = None
        for name, obj in codecs.items():
            extra = 0
            start = seconds()
            if (
                name in ADJUST
                or name.startswith(("ref", "v2", "v3", "v4"))
                or name in ("ek", "ev", "exact", "fullpq")
            ):
                if shared is None:
                    shared = obj.importance(kv, q, info)
                    replay = seconds() - start
                start = seconds()
                extra = replay
                if name.startswith(("v3", "v4")) and obj.feature != "base":
                    from features import apply, features

                    if feat is None:
                        feat = features(model, ids)
                    packet = obj.pack(kv, apply(shared, feat, obj.feature), info)
                elif name in ADJUST:
                    from sensitivity import adjust

                    packet = obj.pack(kv, adjust(shared, name), info)
                elif name.startswith(("ref", "v2", "v3", "v4")):
                    packet = obj.pack(kv, shared, info)
                else:
                    from ablate import mix

                    packet = mix(
                        obj, kv, obj.select(shared, ids.reshape(-1)), name, shared, info
                    )
            else:
                packet = obj.compress(kv, q, info)
            wire = TMP / f"{index}-{name}"
            with wire.open("wb") as f:
                torch.save(packet, f)
            entry["arms"][name] = {
                "enc": seconds() - start + extra,
                "bytes": wire.stat().st_size,
                "peak": torch.cuda.max_memory_allocated(),
            }
            assert not any(
                m._forward_hooks or m._forward_pre_hooks for m in model.modules()
            )
            del packet
        print("sent", index, entry["arms"])
        (TMP / f"meta-{index}").write_text(json.dumps(entry))
        del kv, q, shared


def decode(model, tok, prefixes):
    codecs = {m: engine(m, None, None) for m in methods}
    for i, prefix in enumerate(prefixes):
        index = i * SHARDS + SHARD
        entry = json.loads((TMP / f"meta-{index}").read_text())
        waiting = {}
        for name, obj in codecs.items():
            start = seconds()
            with (TMP / f"{index}-{name}").open("rb") as f:
                packet = torch.load(
                    f,
                    weights_only=True,
                    map_location="cuda" if name in ("ek", "ev", "exact") else "cpu",
                )
            layers = packet if name in ("ek", "ev", "exact") else obj.decompress(packet)
            entry["arms"][name]["dec"] = seconds() - start
            assert len(layers) == 36 and all(
                0 < p[0].size(2) <= len(prefix) for p in layers
            )
            waiting[name] = layers
            del packet, layers
        probes = torch.load(TMP / f"queries-{index}", weights_only=True)
        cut = len(prefix)
        entry["ref"] = []
        _, full, _ = prefill(model, prefix[None].cuda(), 32)
        for suffix in probes:
            ids = torch.cat((prefix, torch.tensor(suffix)))[None].cuda()
            entry["ref"].append(complete(model, tok, full, ids, cut, 24))
            for name, layers in waiting.items():
                t = seconds()
                pred = complete_masked(model, tok, layers, ids, cut, 24)
                item = entry["arms"][name]
                item.setdefault("pred", []).append(pred)
                item.setdefault("times", []).append(
                    entry["pref"] + item["enc"] + item["dec"] + seconds() - t
                )
        print("decoded", index)
        (TMP / f"output-{index}").write_text(json.dumps(entry))
        del waiting, layers, full


def grade():
    OUT.mkdir(parents=True, exist_ok=True)
    result = []
    for index in range(SHARD, count, SHARDS):
        labels = json.loads((TMP / f"labels-{index}").read_text())
        row = json.loads((TMP / f"output-{index}").read_text())

        def scores(pred, labels=labels):
            return [
                int(a.casefold() in p.casefold())
                for p, a in zip(pred, labels, strict=True)
            ]

        row["base"] = scores(row["ref"])
        for item in row["arms"].values():
            item["points"] = scores(item["pred"])
            item["agree"] = [
                int(p.strip() == r.strip())
                for p, r in zip(item["pred"], row["ref"], strict=True)
            ]
        result.append(row)
    (OUT / f"{SHARD}.json").write_text(json.dumps(result, ensure_ascii=False))


if phase == "prepare":
    prepare()
elif phase == "grade":
    grade()
else:
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    model, tok = load_model(), tokenizer()
    with torch.inference_mode():
        {"encode": encode, "decode": decode}[phase](
            model, tok, torch.load(TMP / "prefixes", weights_only=True)
        )
