import json
import os
import sys
from pathlib import Path
from statistics import mean

root = Path(os.getenv("KV_WORK", f"/work/{os.environ['USER']}/edgeai-kv")) / "spectral"
for job in sys.argv[1:]:
    rows = [
        row
        for path in (root / job).glob("*.json")
        for row in json.loads(path.read_text())
    ]
    print(job, len(rows))
    if not rows:
        continue
    for name in rows[0]:
        values = [r[name] for r in rows]
        fields = []
        for metric in ("kl", "agree"):
            splits = [mean(v[metric][i] for v in values) for i in range(6)]
            avg = splits[:3] + [mean(splits[3:])]
            fields.append([round(x, 4) for x in [mean(avg), *avg]])
        size = ""
        if "raw" in values[0]:
            ratio = sum(v["raw"] for v in values) / sum(v["size"] for v in values)
            size = f"ratio={ratio:.2f} max enc={max(v['enc'] for v in values):.2f}s peak={max(v['peak'] for v in values):.2f}"
        print(
            name,
            *fields,
            sum(v["correct"] for v in values),
            "/",
            sum(v["base"] for v in values),
            size,
        )
