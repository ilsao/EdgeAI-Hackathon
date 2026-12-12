import json
import os
import sys
from pathlib import Path
from statistics import mean

base = Path("/work") / os.environ["USER"] / "edgeai-kv" / "distill"
for job in sys.argv[1:]:
    entries = [
        x for file in (base / job).glob("*.json") for x in json.loads(file.read_text())
    ]
    print(job, len(entries))
    if not entries:
        continue
    for name in entries[0]:
        values = [r[name] for r in entries]
        vec = []
        for field in ("kl", "agree"):
            vals = [v[field] for v in values]
            parts = [mean(x[i] for x in vals) for i in range(6)]
            vals = [*parts[:3], mean(parts[3:])]
            vec.append([round(mean(vals), 4)] + [round(x, 3) for x in vals])
        print(
            name,
            *vec,
            "ratio",
            round(mean(v["ratio"] for v in values), 1),
            "sec",
            round(max(v["enc"] for v in values), 1),
            "peak",
            round(max(v["peak"] for v in values), 1),
        )
