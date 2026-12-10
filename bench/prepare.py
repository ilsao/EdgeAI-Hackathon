import itertools
import json
import random
from collections import defaultdict

from common import OFFICIAL, ROOT, WORK, prompt_ids, tokenizer

tok = tokenizer()
templates = json.loads((OFFICIAL / "config/dataset2prompt.json").read_text())
limits = json.loads((OFFICIAL / "config/dataset2maxlen.json").read_text())
rng = random.Random(42)
groups = defaultdict(list)
for task in sorted(templates):
    path = WORK / "data" / (task + ".jsonl")
    if not path.exists():
        continue
    for line in path.open():
        row = json.loads(line)
        prompt = templates[task].format(**row)
        length = len(prompt_ids(tok, prompt))
        if 4096 <= length <= 16384:
            bucket = min((length - 4096) // 4096, 2)
            groups[task, bucket].append(
                {
                    "id": row["_id"],
                    "task": task,
                    "length": length,
                    "prompt": prompt,
                    "answers": row["answers"],
                    "classes": row.get("all_classes"),
                    "limit": limits[task],
                }
            )
for rows in groups.values():
    rng.shuffle(rows)
tasks = sorted({task for task, _ in groups})
rng.shuffle(tasks)
cycles = {task: itertools.cycle(rng.sample(range(3), 3)) for task in tasks}
chosen = []
while len(chosen) < 100:
    before = len(chosen)
    for task in tasks:
        for _ in range(3):
            bucket = next(cycles[task])
            if rows := groups[task, bucket]:
                chosen.append(rows.pop())
                break
        if len(chosen) == 100:
            break
    if len(chosen) == before:
        raise ValueError("Insufficient eligible LongBench samples")
assert len({r["id"] for r in chosen}) == 100
(WORK / "manifest.json").write_text(json.dumps(chosen, ensure_ascii=False))
print("Selected", len(chosen), "rows from", len(tasks), "tasks")

(ROOT / "bench/samples.json").write_text(
    json.dumps([{k: r[k] for k in ("id", "task", "length")} for r in chosen], indent=2)
    + "\n"
)
