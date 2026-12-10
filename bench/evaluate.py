import importlib.util
import json
import os
import sys
import time

import torch
from common import (
    OFFICIAL,
    ROOT,
    WORK,
    generate,
    load_model,
    prefill,
    prompt_ids,
    tokenizer,
)


def codec(path, fraction, model, tok):
    spec = importlib.util.spec_from_file_location("submission", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    obj = module.KVCompressor(model, tok)
    obj.fraction = fraction
    return obj


def seconds():
    torch.cuda.synchronize()
    return time.monotonic()


def score(row, text):
    if str(OFFICIAL) not in sys.path:
        sys.path.insert(0, str(OFFICIAL))
    from eval import dataset2metric

    if row["task"] in {"trec", "triviaqa", "samsum", "lsht"}:
        text = text.lstrip("\n").split("\n")[0]
    return max(
        dataset2metric[row["task"]](text, ans, all_classes=row["classes"])
        for ans in row["answers"]
    )


@torch.inference_mode()
def main():
    mode, phase = sys.argv[1:]
    manifest = json.loads((WORK / "manifest.json").read_text())
    shard = int(os.getenv("SLURM_ARRAY_TASK_ID", "0"))
    rows = manifest[:1] if mode == "smoke" else manifest[shard::8]
    folder = WORK / mode / str(shard)
    folder.mkdir(parents=True, exist_ok=True)
    model, tok = load_model(), tokenizer()
    eos = model.generation_config.eos_token_id
    stop = set(eos if isinstance(eos, list) else [eos])
    if mode == "channels":
        path = ROOT / "calibration_variants/D_channels/compress.py"
        recipes = json.loads((WORK / "channel_calibration/locked.json").read_text())[
            "recipes"
        ]
        codecs = {name: codec(path, 0.05, model, tok) for name in recipes}
        for name, obj in codecs.items():
            obj.recipe = recipes[name]
    elif mode == "packed":
        path = ROOT / "calibration_variants/D_grouped/compress.py"
        codecs = {
            name: codec(path, fraction, model, tok)
            for name, fraction in (("P50", 0.05), ("P55", 0.055), ("P60", 0.06))
        }
    elif mode == "frontier3":
        from frontier_int3 import make_int3

        codecs = make_int3(codec, ROOT, model, tok)
    elif mode == "frontier":
        from frontier_codecs import make_frontier

        codecs = make_frontier(codec, ROOT, model, tok)
    elif mode in ("scale", "english192"):
        codecs = {
            v: codec(
                ROOT / "calibration_variants" / v / "compress.py", 0.05, model, tok
            )
            for v in ("DE" if mode == "english192" else "BCD")
        }
    elif mode == "bilingual":
        codecs = {
            "int4": codec(ROOT / "compresskv_kivi/compress.py", 0.05, model, tok),
            "bilingual": codec(
                ROOT / "compresskv_kivi_bilingual/compress.py", 0.05, model, tok
            ),
        }
    else:
        codecs = {
            "full": None,
            "bf5": codec(ROOT / "compress.py", 0.05, model, tok),
            "int4": codec(ROOT / "compresskv_kivi/compress.py", 0.05, model, tok),
            "bf15": codec(ROOT / "compress.py", 0.015, model, tok),
        }
    results = []
    for row in rows:
        key = row["id"]
        meta_path = folder / (key + ".json")
        if phase == "encode":
            ids = torch.tensor([prompt_ids(tok, row["prompt"])], device="cuda")
            assert ids.shape[1] == row["length"]
            torch.cuda.reset_peak_memory_stats()
            start = seconds()
            first, kv, q = prefill(
                model,
                ids,
                window=32
                if mode in ("frontier", "frontier3", "packed", "channels")
                else 8,
            )
            prefill_s = seconds() - start
            meta = {
                "first": first,
                "raw": sum(t.numel() * t.element_size() for pair in kv for t in pair),
                "variants": {},
                "prefill_peak": torch.cuda.max_memory_allocated(),
            }
            for name, obj in codecs.items():
                torch.cuda.reset_peak_memory_stats()
                start = seconds()
                payload = (
                    kv
                    if obj is None
                    else obj.compress(
                        kv, q, {"input_ids": ids, "context_length": ids.shape[1]}
                    )
                )
                path = folder / (key + name + ".pt")
                torch.save(payload, path)
                meta["variants"][name] = [
                    path.stat().st_size,
                    prefill_s + seconds() - start,
                    torch.cuda.max_memory_allocated(),
                ]
                assert path.stat().st_size <= 2 * meta["raw"]
                del payload
            if mode == "smoke":
                direct = model.generate(
                    ids,
                    attention_mask=torch.ones_like(ids),
                    do_sample=False,
                    max_new_tokens=8,
                    pad_token_id=tok.eos_token_id,
                )
                meta["direct"] = direct[0, ids.shape[1] :].tolist()
            meta_path.write_text(json.dumps(meta))
            del kv, q
        else:
            meta = json.loads(meta_path.read_text())
            for name, obj in codecs.items():
                torch.cuda.reset_peak_memory_stats()
                start = seconds()
                path = folder / (key + name + ".pt")
                payload = torch.load(path, weights_only=True, map_location="cuda")
                kv = payload if obj is None else obj.decompress(payload)
                assert len(kv) == 36 and all(
                    k.shape == v.shape
                    and k.shape[:2] == (1, 8)
                    and k.shape[-1] == 128
                    and 1 <= k.shape[2] <= row["length"]
                    for k, v in kv
                )
                if obj is not None:
                    assert [p[0].shape[2] for p in kv] == obj.budgets(row["length"])
                tokens = generate(
                    model,
                    kv,
                    meta["first"],
                    row["length"],
                    8 if mode == "smoke" else row["limit"],
                    stop,
                )
                size, enc, peak = meta["variants"][name]
                elapsed = enc + seconds() - start
                if name == "full" and mode == "smoke":
                    assert tokens == meta["direct"], (tokens, meta["direct"])
                text = tok.decode(tokens, skip_special_tokens=True)
                results.append(
                    {
                        "id": key,
                        "task": row["task"],
                        "length": row["length"],
                        "variant": name,
                        "prediction": text,
                        "score": score(row, text),
                        "bytes": size,
                        "raw": meta["raw"],
                        "seconds": elapsed,
                        "peak": max(
                            peak,
                            meta["prefill_peak"],
                            torch.cuda.max_memory_allocated(),
                        ),
                    }
                )
                del kv, payload
        print(phase, key, flush=True)
    if phase == "decode":
        dest = folder / "results.json"
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(results, ensure_ascii=False))
        temp.replace(dest)
        for row in rows:
            for name in codecs:
                (folder / (row["id"] + name + ".pt")).unlink()


if __name__ == "__main__":
    main()
