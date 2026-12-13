"""Frozen stratified sample using the English lbfull prompts from exp/dxnn1u."""

import hashlib
import json
import os
import random
import struct
from pathlib import Path

from common import tokenizer
from config import BENCH, DATA, WORK, read, save, sha
from lbtemplates import LB_PROMPTS, LBF_MAXLEN

HERE = Path(__file__).resolve().parent
SEED = "11033b57-v13-recheck"
FOLDER = DATA / "dx-lb"
MANIFEST = HERE / "results/lb-plan.json"


def make():
    tok = tokenizer()
    prior = {
        r["id"]
        for name in ("dev", "validation")
        for r in read(BENCH / f"fixed/{name}.json")
    }
    FOLDER.mkdir(parents=True, exist_ok=True)
    used = set()
    tasks = {}
    rows = []
    for task, limit in LBF_MAXLEN.items():
        src = WORK / "data" / f"{task}.jsonl"
        template = LB_PROMPTS[task][0]
        data = [json.loads(x) for x in src.open()]
        random.Random(SEED + task).shuffle(data)
        chosen = 0
        for row in data:
            key = row["_id"]
            if key in prior or key in used:
                continue
            context = hashlib.sha256(row["context"].encode()).hexdigest()
            if context in used:
                continue
            prompt = template.format(context=row["context"], input=row["input"])
            if len(prompt) > 96000:
                continue
            tail = template.split("{context}")[1].format(input=row["input"])
            assert prompt.endswith(tail)
            text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            boundary = text.index(prompt) + len(prompt) - len(tail)
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = enc["input_ids"]
            if not 4096 <= len(ids) <= 16000:
                continue
            n = next(
                i for i, (a, b) in enumerate(enc["offset_mapping"]) if a >= boundary
            )
            if not 4096 <= n < len(ids):
                continue
            used.update((context, key))
            blob = struct.pack(f"<{len(ids)}I", *ids)
            (FOLDER / f"{key}.ids").write_bytes(blob)
            ref = FOLDER / f"{key}.refs"
            save(ref, {"answers": row["answers"], "classes": row.get("all_classes")})
            rows.append(
                {
                    "id": key,
                    "task": task,
                    "limit": limit,
                    "cut": n,
                    "n": len(ids),
                    "prefix": hashlib.sha256(blob[: 4 * n]).hexdigest(),
                    "sha": hashlib.sha256(blob).hexdigest(),
                    "refs": sha(ref),
                }
            )
            chosen += 1
            if chosen == 10:
                break
        tasks[task] = {"n": chosen, "raw": sha(src)}
        print(task, chosen)
    assert len(rows) >= 100
    load = [0] * 16

    def estimate(r):
        return 5 + r["cut"] / 1000 + 0.08 * (r["limit"] + r["n"] - r["cut"])

    for row in sorted(rows, key=estimate, reverse=True):
        rank = load.index(min(load))
        row["rank"] = rank
        load[rank] += estimate(row)
    result = {
        "job": os.environ["SLURM_ARRAY_JOB_ID"],
        "n": len(rows),
        "seed": SEED,
        "tasks": tasks,
        "rows": rows,
        "source": {
            f: sha(HERE / f)
            for f in ("lbplan.py", "lbtemplates.py", "lbmetrics.py", "reference.py")
        },
    }
    if MANIFEST.exists():
        prior = read(MANIFEST)
        assert all(prior[k] == v for k, v in result.items() if k != "job")
    else:
        save(MANIFEST, result)
    print("selected", len(rows))


if __name__ == "__main__":
    make()
