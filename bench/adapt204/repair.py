"""Recompute just missing adapt204 shards, distributed over the existing allocation."""

import json
import os
import sys
from pathlib import Path

import blocks
import distribute
from fd import f
from screen import KIND


def write(p, v):
    p.write_text(json.dumps(v, allow_nan=False))


job = f.job
assert job == "1027631-204"
root = f.WORK / "adapt204" / job / "repair"
root.mkdir(parents=True, exist_ok=True)


def missing():
    return [i for i in range(16) if not blocks.loc(job, i).is_file()]


def work():
    rank = f.shard
    schedule = distribute.schedule
    combined = []
    rows = []
    todo = missing()
    assert todo
    for sh in todo:
        f.shard = sh
        plan, sources = schedule()
        for row in plan:
            combined.append((sh, row, sources))
    f.shard = rank
    own = combined[rank::16]
    tasks = []
    for sh, (src, tag, ix, local, n), sources in own:
        if local >= 0:
            rows.append(sources[local])
            local = len(rows) - 1
        tasks.append((src, tag, ix, local, n))
    out = root / f"{rank}.json"
    if not tasks:
        write(out, [])
        return
    distribute.schedule = lambda: (tasks, rows)
    blocks.loc = lambda *args: out
    blocks.test(15, ",".join(KIND[2:]))
    x = json.loads(out.read_bytes())
    write(out, [[sh, v] for (sh, _, _), v in zip(own, x, strict=True)])


def merge():
    todo = missing()
    results = [
        r for i in range(16) for r in json.loads((root / f"{i}.json").read_bytes())
    ]
    for sh in todo:
        f.shard = sh
        tasks, _rows = distribute.schedule()
        expected = {(s, t, x, n) for s, t, x, _, n in tasks}
        actual = [v for owner, v in results if owner == sh]
        assert len(expected) == len(actual) and expected == {
            (r["source"], r["tag"], r["ix"], r["n"]) for r in actual
        }
        write(blocks.loc(job, sh), actual)
    print("repaired", todo, len(results))
    write(
        Path(__file__).resolve().parent.parent / "adapt204/results/recovery.json",
        {
            "shards": todo,
            "prefixes": len(results),
            "sequence": os.environ["KV_SEQUENCE"],
        },
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        work()
    else:
        merge()
