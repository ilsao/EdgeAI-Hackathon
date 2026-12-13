"""Development-only first-token screen on the 240 previously used RACE-high train packs.

Call run(task, model, tok) from the resident pool. start/stop are pack offsets
after seeded shuffling, so stop=32 means 160 questions. Each pack is prefilled
once per screen and each candidate stores one packet for all five questions.
choice_mode="cache" populates reference and replay caches without candidates.
choice_mode="summary" accepts runs=[tag, ...] and one worker. The default
choice_mode="screen" fills absent cache entries lazily when cached=True.

This screen does not generate complete answers. exact and invalid use literal
single A/B/C/D token IDs. option_exact restricts argmax to these four tokens.
margin is log P(gold) minus the best log P(other letter). vocab_margin uses
the strongest competitor in the full vocabulary. kl is KL(BF16 || candidate)
over the complete first-token distribution, in nats.
"""
from contextlib import ExitStack
import hashlib
import io
import json
import os
import random
import re
from pathlib import Path

import torch
from transformers import DynamicCache

from common import prefill
from config import BENCH, FILES, WORK, read, save, sha
from dispatch import POOL
from profile_kv import module
from screen import clock, get_objects, set_options


MANIFEST = BENCH / "response175/results/race.json"
LOCK = "7902cc010b92e2a60565ac754bf34540b4f9a6a3f0367ff5d4e9f7a5c357aca3"
DATA = WORK / "response175"
CACHE = POOL / "race-train-first-v1"
LETTERS = "ABCD"
TEACHER = "v13_exact"


def plan(task):
    if sha(MANIFEST) != LOCK:
        raise ValueError("Unexpected RACE-high training manifest")
    rows = read(MANIFEST)
    if [r["dev"] for r in rows] != list(range(240)):
        raise ValueError("Expected exactly the historical development packs")
    random.Random(task.get("seed", 41845)).shuffle(rows)
    return rows[task.get("start", 0):task.get("stop", len(rows))]


def _load(ix, length):
    pp, qp = DATA / f"prefix{ix}.pt", DATA / f"dev{ix}.pt"
    ids = torch.load(pp, map_location="cpu", weights_only=True)
    questions = torch.load(qp, map_location="cpu", weights_only=True)
    if ids.shape != (length,) or not 4096 <= length < 15500 or len(questions) != 5:
        raise ValueError(f"Malformed preexisting pack {ix}")
    if not all(g in tuple(LETTERS) and 0 < len(s) <= 16384 - length for s, g in questions):
        raise ValueError(f"Invalid options or lengths in pack {ix}")
    return ids[None].cuda(), [s for s, _ in questions], [g for _, g in questions], (sha(pp), sha(qp))


def _packed(model, layers, suffixes, n):
    """Score multiple isolated continuations with the same prefix.

    RoPE position IDs restart at n for every question. Cache storage slots
    are contiguous. The suffix square of allowed is block diagonal, each
    block lower triangular. The prefix mask can differ for every KV head.
    """
    sizes = [len(q) for q in suffixes]
    tokens = torch.tensor([sum((list(q) for q in suffixes), [])], device="cuda")
    width = tokens.size(1)
    lengths = torch.tensor(sizes, device=tokens.device)
    endpoint = lengths.cumsum(0) - 1
    seq = torch.arange(len(sizes), device=tokens.device).repeat_interleave(
        lengths, output_size=width
    )
    slot = torch.arange(width, device=tokens.device)
    positions = n + slot - (endpoint + 1 - lengths)[seq]
    causal = (seq[:, None] == seq[None, :]).tril_()
    cache = DynamicCache.from_legacy_cache([pair[:2] for pair in layers])
    flags = [pair[2].all() for pair in layers if len(pair) > 2]
    dense = all(pair[0].size(2) == n for pair in layers) and (
        not flags or bool(torch.stack(flags).all())
    )
    with ExitStack() as stack:
        if dense:
            allowed = torch.nn.functional.pad(causal, (n, 0), value=True)[None, None]
        else:
            allowed = None
            for block, pair in zip(model.model.layers, layers, strict=True):
                mask = pair[2] if len(pair) == 3 else torch.ones(
                    pair[0].shape[:3], dtype=torch.bool, device=tokens.device
                )

                def add_mask(mod, args, kwargs, *, mask=mask):
                    left = mask[:, :, None].expand(-1, -1, width, -1)
                    right = causal.expand(1, mask.size(1), -1, -1)
                    kwargs["attention_mask"] = torch.cat((left, right), -1).repeat_interleave(4, 1)
                    return args, kwargs

                h = block.self_attn.register_forward_pre_hook(add_mask, with_kwargs=True)
                stack.callback(h.remove)
        out = model(
            input_ids=tokens,
            past_key_values=cache,
            position_ids=positions[None],
            cache_position=n + slot,
            attention_mask={"full_attention": allowed},
            logits_to_keep=endpoint,
            use_cache=True,
        )
    return out.logits[0].float().log_softmax(-1)


def first(model, layers, suffixes, n, packed=True):
    # The serial option retains the same attention and position convention.
    if packed:
        return _packed(model, layers, suffixes, n)
    return torch.cat([_packed(model, layers, [s], n) for s in suffixes])


def _scores(logp, teacher, gold, letters, tok):
    ids = torch.tensor([LETTERS.index(x) for x in gold], device=logp.device)
    index = torch.arange(len(gold), device=logp.device)
    correct_id = letters[ids]
    opt = logp[:, letters]
    correct = opt[index, ids]
    opt_other = opt.scatter(1, ids[:, None], -torch.inf).amax(-1)
    best = logp.argmax(-1)
    choice = opt.argmax(-1)
    top2, top_ids = logp.topk(2, dim=-1)
    runner = torch.where(top_ids[:, 0] == correct_id, top2[:, 1], top2[:, 0])
    divergence = (teacher.exp() * (teacher - logp)).sum(-1)
    values = torch.stack([
        best.float(), choice.float(), correct - opt_other, correct - runner,
        correct, logp[index, best], divergence, (best == teacher.argmax(-1)).float(),
    ], -1).cpu().tolist()
    lookup = dict(zip(letters.tolist(), LETTERS))
    result = []
    for g, row in zip(gold, values, strict=True):
        token, pick, margin, vocab_margin, score, prob, kl, agree = row
        token = int(token)
        text = tok.decode([token], skip_special_tokens=False)
        result.append(dict(
            gold=g, argmax=token, text=text, option_argmax=LETTERS[int(pick)],
            exact=int(lookup.get(token) == g), invalid=int(token not in lookup),
            normalized=int(text.strip().upper() == g),
            option_exact=int(LETTERS[int(pick)] == g), margin=margin,
            vocab_margin=vocab_margin, gold_logp=score, argmax_logp=prob,
            agree=int(agree), kl=kl,
        ))
    return result


def _cache_key(task, model):
    # Prevent silent reuse when model, replay code, input formatting or
    # question-packing mode changes. Source file digests are added per pack.
    weights = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
               for p in sorted((WORK / "model").glob("*.safetensors"))]
    parts = [LOCK, weights, sha(Path(__file__)), torch.__version__, str(model.dtype),
             torch.cuda.get_device_name(), sha(BENCH / "common.py"),
             sha(WORK / "model/config.json"), sha(WORK / "model/tokenizer.json"),
             sha(FILES / TEACHER / "compress.py"), sha(FILES / TEACHER / "assets.pt"),
             bool(task.get("packed", True)), bool(task.get("cache_future", False))]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _reference(task, model, prefix, kv, q, suffixes, fingerprint, ix, replay):
    cached = task.get("cached", True)
    packed = task.get("packed", True)
    cache = CACHE / f"{ix:03d}-{fingerprint}.pt"
    if cached and cache.exists():
        data = torch.load(cache, map_location="cuda", weights_only=True)
        if data["key"] != fingerprint:
            raise ValueError(f"Wrong cached reference for pack {ix}")
        if task.get("check_packing") and packed and "packing" not in data:
            serial = first(model, kv, suffixes, prefix.size(1), False)
            data["packing"] = dict(
                max_abs=float((serial - data["teacher"]).abs().max()),
                agree=int((serial.argmax(-1) == data["teacher"].argmax(-1)).sum()),
            )
        return data, True
    n = prefix.size(1)
    data = dict(key=fingerprint)
    if cached:
        refmod, ref = replay
        info = dict(input_ids=prefix, context_length=n)
        data["scores"] = ref.importance(kv, q, info)
        if task.get("cache_future"):
            data["peaks"] = refmod.sample_future(ref, kv, prefix)
    data["teacher"] = first(model, kv, suffixes, n, packed)
    if task.get("check_packing") and packed:
        serial = first(model, kv, suffixes, n, False)
        data["packing"] = dict(
            max_abs=float((serial - data["teacher"]).abs().max()),
            agree=int((serial.argmax(-1) == data["teacher"].argmax(-1)).sum()),
        )
    if cached:
        CACHE.mkdir(exist_ok=True)
        tmp = cache.with_suffix(f".{os.getpid()}.{task['tag']}.tmp")
        torch.save({k: v.cpu() if torch.is_tensor(v) else v for k, v in data.items()}, tmp)
        tmp.replace(cache)
    return data, False


def _restore_attr(obj, key, previous):
    if previous is None:
        delattr(obj, key)
    else:
        setattr(obj, key, previous)


def _bind(stack, obj, key, value):
    old = vars(obj).get(key)
    setattr(obj, key, value)
    stack.callback(_restore_attr, obj, key, old)


def _candidates(task, objects, model, tok, prefix, kv, q, data, suffixes, gold, letters):
    n = prefix.size(1)
    info = dict(input_ids=prefix, context_length=n)
    results = {}
    for name, (mod, obj, digest) in objects.items():
        with ExitStack() as stack:
            if "scores" in data:
                scores = data["scores"]
                _bind(stack, obj, "importance", lambda *_: scores.clone())
            if "peaks" in data:
                peaks = data["peaks"]
                _bind(stack, mod, "sample_future", lambda *_: peaks.clone())
            if task.get("share_preparation"):
                # As in screen.py, this option is for variants that only
                # change allocation, encoding or decoding after preparation.
                prepared = obj.prepare(kv, q, info)
                _bind(stack, obj, "prepare", lambda *_: prepared)
            for label, opts in task["variants"][name].items():
                if label in results or label == "bf16":
                    raise ValueError(f"Duplicate or reserved variant label {label}")
                old = set_options(obj, opts)
                try:
                    torch.cuda.reset_peak_memory_stats()
                    start = clock()
                    if task.get("fast", False):
                        packet = obj.encode_packet(kv, q, info, False)
                    else:
                        packet = obj.compress(kv, q, info)
                    buf = io.BytesIO()
                    torch.save(packet, buf)
                    size = buf.tell()
                    a = clock()
                    layers = obj.decompress(packet)
                    b = clock()
                    del packet, buf
                    logp = first(model, layers, suffixes, n, task.get("packed", True))
                    end = clock()
                    results[label] = dict(
                        name=name, source=digest, raw=147456 * n, size=size,
                        enc=a-start, dec=b-a, scoring=end-b,
                        peak=torch.cuda.max_memory_allocated(),
                        questions=_scores(logp, data["teacher"], gold, letters, tok),
                    )
                    del layers, logp
                finally:
                    set_options(obj, old)
        if task.get("share_preparation"):
            del prepared
    return results


@torch.inference_mode()
def run(task, model, tok):
    mode = task.get("choice_mode", "screen")
    if mode == "summary":
        return summary(task, model, tok)
    if mode not in ("screen", "cache"):
        raise ValueError(f"Unknown choice_mode {mode!r}")
    if mode == "cache" and not task.get("cached", True):
        raise ValueError("choice_mode=cache needs cached=True")
    rows = plan(task)
    out = POOL / "results" / task["tag"]
    objects = get_objects(task, model, tok) if mode == "screen" else {}
    reference = None
    if task.get("cached", True):
        source = module(TEACHER)
        reference = source, source.KVCompressor(model, tok)
    letter_ids = [tok.encode(s, add_special_tokens=False) for s in LETTERS]
    if not all(len(x) == 1 for x in letter_ids) or len({x[0] for x in letter_ids}) != 4:
        raise ValueError("Expected distinct single-token A/B/C/D choices")
    letters = torch.tensor([x[0] for x in letter_ids], device="cuda")
    key = _cache_key(task, model)
    for row in rows[task["part"]::task["parts"]]:
        ix, n = row["dev"], row["n"]
        dest = out / f"race-{ix:03d}.json"
        if dest.exists():
            continue
        start = clock()
        prefix, suffixes, gold, hashes = _load(ix, n)
        fingerprint = hashlib.sha256((key + "".join(hashes)).encode()).hexdigest()
        # Prefix alone is passed to prefill, replay and all compression calls.
        _, kv, q = prefill(model, prefix, 32)
        data, hit = _reference(task, model, prefix, kv, q, suffixes, fingerprint, ix, reference)
        base = _scores(data["teacher"], data["teacher"], gold, letters, tok)
        results = _candidates(task, objects, model, tok, prefix, kv, q, data, suffixes, gold, letters)
        record = dict(
            dev=ix, length=n, fingerprint=fingerprint, cached=hit,
            packed=bool(task.get("packed", True)), packing=data.get("packing"),
            fast=bool(task.get("fast", False)), bf16=base, results=results,
        )
        save(dest, record)
        print("choices", ix, n, round(clock()-start, 2), "hit" if hit else "fresh",
              [(label, sum(x["exact"] for x in v["questions"])) for label, v in results.items()])
        del kv, q, prefix, data


def _aggregate(rows):
    out = {}
    labels = list(rows[0]["results"])
    if any(set(r["results"]) != set(labels) for r in rows):
        raise ValueError("Inconsistent choice variant sets")
    if any(len(r["bf16"]) != 5 for r in rows):
        raise ValueError("Expected five questions per development pack")
    teacher = [q for r in rows for q in r["bf16"]]
    bf = sum(x["exact"] for x in teacher)
    for label in ["bf16", *labels]:
        variants = [r["results"][label] for r in rows] if label != "bf16" else []
        items = [q for v in variants for q in v["questions"]] if variants else teacher
        if any(a["gold"] != b["gold"] for a, b in zip(items, teacher, strict=True)):
            raise ValueError(f"Unpaired questions for {label}")
        count = len(items)
        sums = {k: sum(q[k] for q in items) for k in (
            "exact", "normalized", "invalid", "option_exact", "agree", "kl",
            "margin", "vocab_margin", "gold_logp",
        )}
        held = sum(a["exact"] * b["exact"] for a, b in zip(items, teacher, strict=True))
        correct = sums["exact"]
        result = dict(
            packs=len(rows), n=count, correct=correct, bf16=bf,
            accuracy=round(correct / count, 6),
            performance=round(100 * correct / bf, 4) if bf else None,
            retained=held, retention=round(held / bf, 6) if bf else None,
            lost=bf-held, gained=correct-held,
            normalized=sums["normalized"], option_correct=sums["option_exact"],
            invalid=sums["invalid"], agree=sums["agree"],
            kl=round(sums["kl"] / count, 6),
            margin=round(sums["margin"] / count, 6),
            vocab_margin=round(sums["vocab_margin"] / count, 6),
            gold_logp=round(sums["gold_logp"] / count, 6),
        )
        if variants:
            if len({(r["name"], r["source"]) for r in variants}) != 1:
                raise ValueError(f"Mixed code versions for {label}")
            raw, size = (sum(v[k] for v in variants) for k in ("raw", "size"))
            result.update(
                name=variants[0]["name"], source=variants[0]["source"],
                ratio=round(raw / size, 2),
                enc_dec_per_pack=round(sum(v["enc"] + v["dec"] for v in variants) / len(rows), 4),
                scoring_per_pack=round(sum(v["scoring"] for v in variants) / len(rows), 4),
                peak_gib=round(max(v["peak"] for v in variants) / 2**30, 3),
                margin_delta=round((sums["margin"] - sum(t["margin"] for t in teacher)) / count, 6),
            )
        out[label] = result
    return out


def summarize(tag, partial=False):
    """Aggregate exactly paired training packs and save one report per run."""
    if not re.fullmatch("[a-z0-9_]+", tag):
        raise ValueError("Invalid run tag")
    folder = POOL / "results" / tag
    spec = read(folder / "run.json")
    expected = [row["dev"] for row in plan(spec)]
    missing, rows = [], []
    for ix in expected:
        path = folder / f"race-{ix:03d}.json"
        if not path.exists():
            missing.append(ix)
            continue
        row = read(path)
        if row["dev"] != ix:
            raise ValueError(f"Wrong pack index at {path}")
        rows.append(row)
    if not rows or (missing and not partial):
        raise ValueError(f"{tag} is incomplete, {len(missing)} missing packs")
    report = dict(
        source="response175 RACE-high train development only", manifest=LOCK,
        mode="first token", missing=missing, expected=len(expected),
        packed=spec.get("packed", True), cache_hits=sum(row["cached"] for row in rows),
        rate_is_final=not spec.get("fast", False), all=_aggregate(rows),
    )
    for label, low, high in (("4-8k", 4096, 8192), ("8-12k", 8192, 12288), ("12-16k", 12288, 16384)):
        group = [r for r in rows if low <= r["length"] < high]
        if group:
            report[label] = _aggregate(group)
    checked = [r["packing"] for r in rows if r["packing"] is not None]
    if checked:
        report["packing"] = dict(
            questions=5 * len(checked), agree=sum(x["agree"] for x in checked),
            max_abs=max(x["max_abs"] for x in checked),
        )
    save(folder / ("partial.json" if missing else "summary.json"), report)
    print("choices", tag, report["all"])
    return report


def summary(task, model=None, tok=None):
    """Single-rank resident worker entry point for choice_mode=summary."""
    if task.get("part", 0):
        return
    return {tag: summarize(tag, task.get("partial", False)) for tag in task["runs"]}

