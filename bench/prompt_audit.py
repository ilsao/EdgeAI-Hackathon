"""Run one paired LongBench condition per pair of independent Slurm processes."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from common import DynamicCache, ROOT, WORK, generate, load_model, prefill, prompt_ids, tokenizer
from evaluate import codec, score


COMPACT_TASKS = {
    "narrativeqa": "Use the story to answer in a short phrase, without explanation.",
    "qasper": 'Answer from the paper in a phrase or sentence. For yes/no questions give yes or no. If evidence is insufficient, reply "unanswerable".',
    "multifieldqa_en": "Give only the short answer supported by the text.",
    "multifieldqa_zh": "根据材料，用中文简短作答，只写答案。",
    "hotpotqa": "Use the passages to answer. Give only the answer.",
    "2wikimqa": "Use the passages to answer. Give only the answer.",
    "musique": "Use the passages to answer. Give only the answer.",
    "dureader": "根据所给文章，用中文回答问题。",
    "gov_report": "Summarize the government report in one page.",
    "multi_news": "Write a one-page summary covering the news reports.",
    "vcsum": "请用中文总结会议内容。",
    "qmsum": "Answer the query about the meeting in one or more sentences.",
    "trec": "Classify the question using the labels in the examples.",
    "triviaqa": "Follow the examples and give only the answer.",
    "samsum": "Follow the examples and summarize the dialogue in a few short sentences.",
    "lsht": "参照示例，给出这则新闻的类别。",
    "passage_count": "Count distinct paragraphs after removing duplicates. Return just the number.",
    "passage_retrieval_en": 'Find the paragraph matching the abstract. Reply in the format "Paragraph N".',
    "passage_retrieval_zh": "找出与摘要对应的段落，只按“段落N”的格式作答。",
    "lcc": "Complete the code. Output the next line.",
    "repobench-p": "Continue the code below. Output the next line.",
}

ARMS = {
    "identity": "diagnostic_submissions/full_bf16",
    "bf5": "diagnostic_submissions/D_5pct_bf16",
    "kitty": "calibration_variants/D_kitty",
}


def make_input(tok, row, source, condition):
    if condition == "original":
        ids = prompt_ids(tok, row["prompt"])
        assert len(ids) == row["length"]
        return ids, len(ids)

    # Keep the examples/document and task input verbatim, including code whitespace.
    prefix = source["context"]
    task = row["task"]
    if task == "repobench-p":
        suffix = source["input"] + "\n\n" + COMPACT_TASKS[task]
    else:
        suffix = "\n\n" + COMPACT_TASKS[task]
        if source["input"]:
            suffix += "\n\n" + source["input"]
    prompt = row["prompt"] if condition == "original_delayed" else prefix + suffix
    rendered = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    boundary = rendered.index(prompt) + prompt.index(prefix) + len(prefix)
    enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    assert ids == prompt_ids(tok, prompt)
    # A token that straddles the boundary stays in the suffix.
    cut = next(i for i, (_, end) in enumerate(enc["offset_mapping"]) if end > boundary)
    assert 0 < cut < len(ids)
    return ids, cut if condition in {"delayed", "original_delayed"} else len(ids)


def complete(model, tok, pairs, ids, cut, limit):
    # For visible prompts replay the last prompt token from each restored cache.
    if cut == ids.size(1):
        pairs = [(k[:, :, :-1], v[:, :, :-1]) for k, v in pairs]
        cut -= 1
    cache = DynamicCache.from_legacy_cache(pairs)
    # A single query can see all retained positions. This also handles the
    # different per-layer cache lengths without a shared padding/causal mask.
    for i in range(cut, ids.size(1)):
        pos = torch.tensor([i], device=ids.device)
        out = model(input_ids=ids[:, i:i+1], past_key_values=cache,
                    cache_position=pos, position_ids=pos[None],
                    attention_mask={"full_attention": None}, use_cache=True,
                    logits_to_keep=1)
        cache = out.past_key_values
    eos = model.generation_config.eos_token_id
    stop = set(eos if isinstance(eos, list) else [eos])
    first = out.logits[:, -1].argmax(-1).item()
    tokens = generate(model, list(cache.to_legacy_cache()), first, ids.size(1), limit, stop)
    return tok.decode(tokens, skip_special_tokens=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["encode", "decode"])
    parser.add_argument("condition", choices=["original", "compact", "delayed", "original_delayed"])
    parser.add_argument("--full-positions", action="store_true")
    args = parser.parse_args()
    shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
    rows = json.loads((WORK / "manifest.json").read_text())[shard::16]
    scratch = Path(os.environ["AUDIT_TMP"])
    outdir = WORK / "prompt-audit" / os.environ["SLURM_ARRAY_JOB_ID"] / args.condition
    outdir.mkdir(parents=True, exist_ok=True)
    tok, model = tokenizer(), load_model()
    arms = ARMS
    if args.full_positions:
        arms = {
            "full_kitty": "diagnostic_submissions/full_kitty",
            "full_mixkvq": "diagnostic_submissions/full_mixkvq",
            "mix5": "calibration_variants/D_mixkvq",
        }
    codecs = {arm: codec(ROOT / path / "compress.py", 1.0 if arm.startswith("full_") else 0.05, model, tok)
              for arm, path in arms.items()}
    sources = {}
    if args.phase == "encode" and args.condition != "original":
        wanted = {r["id"] for r in rows}
        for task in {r["task"] for r in rows}:
            with (WORK / "data" / (task + ".jsonl")).open() as f:
                for line in f:
                    item = json.loads(line)
                    if item["_id"] in wanted:
                        sources[item["_id"]] = item
    results = []
    for row in rows:
        base = scratch / row["id"]
        meta = base.with_suffix(".json")
        if args.phase == "encode":
            tokens, cut = make_input(tok, row, sources.get(row["id"]), args.condition)
            ids = torch.tensor([tokens], device="cuda")
            _, kv, q = prefill(model, ids[:, :cut], window=32)
            rec = {"id": row["id"], "task": row["task"], "ids": tokens, "cut": cut,
                   "raw": sum(t.nbytes for pair in kv for t in pair)}
            rec["compress_s"] = {}
            for arm, obj in codecs.items():
                torch.cuda.synchronize()
                start = perf_counter()
                packed = obj.compress(kv, q, {"input_ids": ids[:, :cut], "context_length": cut})
                torch.cuda.synchronize()
                rec["compress_s"][arm] = perf_counter() - start
                file = base.with_suffix("." + arm)
                torch.save(packed, file)
                assert file.stat().st_size <= 2 * rec["raw"]
                del packed
            rec["reference"] = complete(model, tok, kv, ids, cut, row["limit"])
            meta.write_text(json.dumps(rec, ensure_ascii=False))
        else:
            rec = json.loads(meta.read_text())
            ids = torch.tensor([rec.pop("ids")], device="cuda")
            rec["length"] = ids.size(1)
            rec["ref_score"] = score(row, rec["reference"])
            for arm, obj in codecs.items():
                file = base.with_suffix("." + arm)
                packed = torch.load(file, weights_only=True, map_location="cuda")
                torch.cuda.synchronize()
                start = perf_counter()
                pairs = obj.decompress(packed)
                torch.cuda.synchronize()
                codec_s = perf_counter() - start + rec["compress_s"][arm]
                if arm.startswith("full_"):
                    shape = (1, 8, rec["cut"], 128)
                    assert len(pairs) == 36 and all(k.shape == v.shape == shape for k, v in pairs)

                pred = complete(model, tok, pairs, ids, rec["cut"], row["limit"])
                rec[arm] = {"prediction": pred, "score": score(row, pred), "bytes": file.stat().st_size, "codec_s": codec_s}
                if arm == "identity":
                    assert pred == rec["reference"], row["id"]
                del pairs, packed
                file.unlink()
            results.append(rec)
        print(args.phase, args.condition, row["task"], row["id"], flush=True)
    if args.phase == "decode":
        (outdir / f"{shard}.json").write_text(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
