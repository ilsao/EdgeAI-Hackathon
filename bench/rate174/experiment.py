"""Fixed, question-delayed and full prompt paired trials."""

import hashlib
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mixed"))
import experiment as ref
from experiment import f, generate, read

phase, split, name, trial, modes = sys.argv[1:]
modes = modes.split(",")
dest = f.WORK / "rate174" / f.job
submission = f.ROOT / "highrate/submissions" / name
lock = {
    k: hashlib.sha256((submission / k).read_bytes()).hexdigest()
    for k in ("compress.py", "assets.pt")
}
if (HERE / (name + ".json")).exists():
    assert lock == read(HERE / (name + ".json"))
if split in ("dev", "validation"):
    rows = ref.batch(split)
elif split in ("devfull", "valfull"):
    rows = [
        r
        for r in ref.manifest("dev" if split == "devfull" else "validation")
        if r["shard"] == f.shard
    ]
elif split == "smoke":
    rows = ref.batch("dev")[:1]
else:
    raise ValueError(split)
f.batch = lambda: rows


def alternate(tok, prefix, suffix, mode):
    # Preserve the original separately tokenized task and context content.
    # Generate these prompts only in the evaluator, never inside the codec.
    def ids(s):
        return torch.tensor(tok.encode(s, add_special_tokens=False))

    template = tok.apply_chat_template(
        [{"role": "user", "content": "CONTENT"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    header_text, tail_text = template.split("CONTENT")
    header, tail = ids(header_text), ids(tail_text)
    text = tok.decode(prefix.tolist())
    assert text.startswith(header_text)
    article = ids(text[len(header_text) :])
    assert suffix[-tail.numel() :].equal(tail)
    request = suffix[: -tail.numel()]
    if mode == "front":
        return torch.cat((header, request, ids("\n\nContext:\n"), article, tail))
    if mode == "plain":
        return torch.cat((article, request, ids("\nAnswer:")))
    if mode == "custom":
        return torch.cat(
            (ids("### User\n"), article, request, ids("\n\n### Assistant\n"))
        )
    raise ValueError(mode)


@torch.inference_mode()
def compute(enc):
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 30 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        model, tok = f.load_model(), f.tokenizer()
    stamp = [p._version for p in model.parameters()]
    obj = f.codec(
        submission / "compress.py", 1, model if enc else None, tok if enc else None
    )
    assert not f.hooks(model)
    for i, prefix in enumerate(torch.load(f.tmp / "prefixes", weights_only=True)):
        r = rows[i]
        for mode in modes:
            torch.cuda.reset_peak_memory_stats()
            path = f.tmp / f"{i}.{mode}"
            meta = f.tmp / f"{i}.{mode}.json"
            if enc and mode == "delayed":
                ids = prefix[None].cuda()
            else:
                suffix, limit = torch.load(f.tmp / f"suffix{i}", weights_only=True)
                assert limit == r["limit"]
                ids = torch.cat([prefix, suffix])[None].cuda()
            n = r["cut"] if mode == "delayed" else r["length"]
            if mode not in ("delayed", "prompt"):
                ids = alternate(tok, prefix, suffix, mode)[None].cuda()
                n = ids.numel()
                assert 4096 <= n <= 16384
            genmode = "delayed" if mode == "delayed" else "prompt"
            if enc:
                assert n == ids.numel()
                start = f.seconds()
                _, kv, q = f.prefill(model, ids, obj.query_window)
                pre = f.seconds() - start
                info = {"input_ids": ids, "context_length": n}
                item = {
                    "id": r["id"],
                    "task": r["task"],
                    "mode": mode,
                    "raw": n * 147456,
                    "pre": pre,
                    "n": n,
                    "versions": {},
                    "lock": lock,
                }
                if trial == "sweep":
                    start = f.seconds()
                    stats = obj.probe(kv, ids)
                    probing = f.seconds() - start
                    state = obj.prepare(kv, q, info)
                    shared = f.seconds() - start
                    item["probe"] = probing
                    arms = ["p32", "p96", "p192", "b32"]
                else:
                    shared = 0
                    arms = ["test"]
                for arm in arms:
                    start = f.seconds()
                    if trial == "sweep":
                        obj.reserve = int(arm[1:])
                        obj.boost = 0.2 if arm[0] == "b" else 0.0
                        blob = obj.allocate(kv, *state, stats)
                    else:
                        blob = obj.compress(kv, q, info)
                    elapsed = f.seconds() - start + shared
                    target = Path(str(path) + "." + arm)
                    start = f.seconds()
                    with target.open("wb") as stream:
                        torch.save(blob, stream)
                    dump = f.seconds() - start
                    size = target.stat().st_size
                    assert 0 < 174 * size <= item["raw"]
                    obs = {"size": size, "compress": elapsed, "dump": dump}
                    if trial == "sweep":
                        fields = blob[0][0]
                        obs.update(
                            n_detail=len(blob[1][0]),
                            gains=fields[-1].numel(),
                            count=len(fields[4]),
                            mask=fields[3].numel(),
                        )
                    item["versions"][arm] = obs
                    del blob
                if trial == "sweep":
                    del state, stats
                del kv, q
            else:
                item = read(meta)
                assert lock == item["lock"]
                for arm, obs in item["versions"].items():
                    start = f.seconds()
                    with Path(str(path) + "." + arm).open("rb") as stream:
                        blob = torch.load(stream, weights_only=True, map_location="cpu")
                    obs["load"] = f.seconds() - start
                    start = f.seconds()
                    layers = obj.decompress(blob)
                    obs["restore"] = f.seconds() - start
                    del blob
                    assert len(layers) == 36 and all(
                        k.shape == v.shape == (1, 8, n, 128)
                        and k.dtype == v.dtype == torch.bfloat16
                        and m.dtype == torch.bool
                        and m.shape == (1, 8, n)
                        for k, v, m in layers
                    )
                    start = f.seconds()
                    obs["text"] = generate(
                        model, tok, layers, ids, n, r["limit"], genmode
                    )
                    obs["decode"] = f.seconds() - start
                    del layers
                if trial != "paired" and (
                    split in ("devfull", "valfull") or mode not in ("delayed", "prompt")
                ):
                    _, full, q = f.prefill(model, ids[:, :n], obj.query_window)
                    del q
                    item["baseline"] = generate(
                        model, tok, full, ids, n, r["limit"], genmode
                    )
                    del full
            assert not f.hooks(model) and stamp == [
                p._version for p in model.parameters()
            ]
            item["peak"] = max(item.get("peak", 0), torch.cuda.max_memory_allocated())
            meta.write_text(json.dumps(item))
            print(
                phase,
                i,
                mode,
                n,
                round(item["peak"] / 2**30, 2),
                {
                    k: round(v.get("restore", v["compress"]), 3)
                    for k, v in item["versions"].items()
                },
                flush=True,
            )


def grade():
    def normal(x):
        return " ".join(x.casefold().split())

    labels = f.source(rows, ("answers", "all_classes"))
    previous = {}
    if trial == "paired":
        assert split in ("valfull", "validation")
        prior_name = "1021049" if split == "valfull" else "1021028"
        parent = f.WORK / "rate174" / prior_name
        previous = {
            (x["id"], x["mode"]): x
            for j in range(16)
            for x in read(parent / f"{j}.json")
        }
        expected = read(HERE / "adaptive174.json")
    historical = {}
    if split in ("dev", "smoke", "validation"):
        folder = f.WORK / "mixed" / ("1020819" if split == "validation" else "1020792")
        historical = {x["id"]: x for j in range(16) for x in read(folder / f"{j}.json")}
    out = []
    for i, r in enumerate(rows):
        x = labels[r["id"]]
        spec = {**r, "answers": x["answers"], "classes": x["all_classes"]}
        refs = [normal(a) for a in x["answers"] if isinstance(a, str) and normal(a)]

        def points(text, spec=spec, refs=refs):
            clean = normal(text)
            return {
                "lb": float(f.score(spec, text)),
                "contains": int(any(a in clean for a in refs)),
                "exact": int(clean in refs),
            }

        for mode in modes:
            item = read(f.tmp / f"{i}.{mode}.json")
            assert item["lock"] == lock
            if trial == "paired":
                saved = previous[(r["id"], mode)]
                assert (
                    saved["lock"] == expected
                    and saved["task"] == item["task"]
                    and saved["n"] == item["n"]
                )
                item["base"] = saved["base"]
                item["control"] = saved["versions"]["test"]["score"]
                item["reference_job"] = prior_name
            elif "baseline" in item:
                item["base"] = points(item.pop("baseline"))
            else:
                hist = historical[r["id"]][mode]["scores"]
                item["base"] = hist["base"]
                item["control"] = hist["control"]
            for obs in item["versions"].values():
                obs["score"] = points(obs.pop("text"))
            out.append(item)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{f.shard}.json").write_text(json.dumps(out))
    print(len(out), "graded")


if phase == "prepare":
    ref.prepare(rows)
elif phase == "grade":
    grade()
else:
    assert phase in ("encode", "decode")
    compute(phase == "encode")
