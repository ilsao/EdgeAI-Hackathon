"""Reassign development records using only positions, durations and lengths."""

import json
import re
from pathlib import Path

import splits
import torch
from cache185 import fingerprint
from fd import f
from mc import DATA
from shared185 import folder

HERE = Path(__file__).resolve().parent


def schedule():
    plan = []
    before = []
    for sh in range(16):
        file = f.ROOT / f"logs/slurm/slurm-1027631-012-blocks202-rank{sh}.out"
        entries = re.findall(
            r"^(race|delayed) (\d+) (\d+) ([\d.]+)$", file.read_text(), re.MULTILINE
        )
        assert entries
        before.append(sum(float(t) for tag, i, n, t in entries))
        for tag, ix, n, elapsed in entries:
            # Three reconstructions vs four in the prior timing trace.
            estimate = 1.0 + 0.75 * float(elapsed)
            plan.append((estimate, sh, tag, int(ix), int(n)))
    assert len(plan) == len({x[1:4] for x in plan}) == 480
    workload = [0.0] * 16
    tasks = [[] for _ in range(16)]
    for cost, sh, tag, ix, n in sorted(plan, reverse=True):
        owner = min(range(16), key=workload.__getitem__)
        workload[owner] += cost
        tasks[owner].append((sh, tag, ix, n))
    if f.shard == 0:
        report = {"prior_seconds": before, "estimates": workload, "queues": tasks}
        (HERE / "results" / "schedule.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
    fixed = splits.manifest("dev")
    rows = []
    work = []
    for sh, tag, ix, n in tasks[f.shard]:
        if tag == "delayed":
            i = len(rows)
            r = [v for v in fixed if v["shard"] == sh][ix]
            assert n == r["cut"]
            rows.append(r)
        else:
            i = -1
            assert ix % 16 == sh
        work.append((sh, tag, ix, i, n))
    return work, rows


def setup(rows):
    f.batch = lambda: rows
    f.prepare()
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 35 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with torch.inference_mode(False):
        return f.load_model(), f.tokenizer()


def examples(tasks):
    prefixes = torch.load(f.tmp / "prefixes", weights_only=True)
    for sh, tag, ix, i, n in tasks:
        ids = (
            prefixes[i]
            if tag == "delayed"
            else torch.load(DATA / f"prefix{ix}.pt", weights_only=True)
        )
        assert ids.numel() == n
        yield sh, tag, ix, i, ids[None].cuda()


def features(sh, tag, ix, ids):
    name = f"{sh}-{tag}-{ix}.pt"
    path = next(
        p for src in ("1024266", "1024571") if (p := folder(src) / name).exists()
    )
    row = torch.load(path, weights_only=True, map_location="cpu")
    assert row["tag"] == tag and row["hash"] == fingerprint(ids)
    return row
