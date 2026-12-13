"""Independently verify each answer shard after batch teardown failed."""

import json
import math

from actual import report
from fd import HERE, result
from make import digest
from shared185 import folder
from splits import manifest


def main():
    ledger = []
    ids = set()
    for i in range(16):
        path = result("answers", "1025645", i)
        rows = json.loads(path.read_bytes())
        fixed = [r for r in manifest("dev") if r["shard"] == i]
        baseline = folder("1024984" if i < 8 else "1024985") / f"real-{i}.json"
        refs = {
            r["id"]: r
            for r in json.loads(baseline.read_bytes())
            if r["mode"] == "delayed"
        }
        assert len(refs) == len(fixed) == len(rows)
        for r, t in zip(rows, fixed, strict=True):
            k = r["id"]
            assert k == t["id"] and k not in ids and r["n"] == t["cut"]
            assert r["mode"] == "delayed" and refs[k]["n"] == r["n"]
            assert r["base"] == refs[k]["base"] and math.isfinite(r["base"])
            assert set(r["score"]) == set(refs[k]["score"]) | {"weak", "wide", "lean"}
            assert all(math.isfinite(v) and 0 <= v <= 1 for v in r["score"].values())
            assert all(r["score"][name] == v for name, v in refs[k]["score"].items())
            ids.add(k)
        ledger.append({"rank": i, "sha256": digest(path), "n": len(rows)})
    assert len(ids) == 240
    (HERE / "results" / "checked-shards.json").write_text(
        json.dumps(ledger, indent=2) + "\n"
    )
    report("answers", "1025645")


if __name__ == "__main__":
    main()
