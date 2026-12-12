"""Join unchanged paired measurements to the rerun using exact token hashes."""

import json

from protocol import HERE, STORE, sha

INITIAL = HERE / "results/initial"


def subset(rows, shard):
    assert 0 <= shard < 3
    changed = [r for r in rows if r["task"] in {"vt", "cwe"}]
    assert len(changed) == 19
    return changed[shard::3]


def merge(job, manifest, digest):
    old_data = (INITIAL / "plan.json").read_bytes()
    prior = json.loads(old_data)
    assert (
        sha(old_data)
        == "412d4cc48ca3219f5c2350bb5db8d67cbec145a1a517fbcc52e9c04b38cd9dfc"
    )
    for k in ("source", "seed", "revision", "lock"):
        assert manifest[k] == prior[k]
    old = (INITIAL / "rows.json").read_bytes()
    assert (
        sha(old) == "cd904a82c4363dd5f9df9441c70ea4639212c510483a9287d05c0ce05721cb46"
    )
    previous = {r["id"]: r for r in json.loads(old)}
    rows = manifest["rows"]
    changed = {}
    for shard in range(3):
        src = json.loads((STORE / job / f"{shard}.json").read_text())
        assert src["plan_sha256"] == digest
        for r, metrics in zip(subset(rows, shard), src["rows"], strict=True):
            assert metrics["id"] == r["id"] and metrics.keys() & r.keys() == {"id"}
            changed[r["id"]] = (shard, metrics)
    assert len(changed) == 19
    for r in rows:
        rid = r["id"]
        if rid in changed:
            shard, metrics = changed[rid]
            r.update(metrics)
            r.update(source_job=job, source_shard=shard)
        else:
            oldrow = previous[rid]
            assert all(oldrow[k] == v for k, v in r.items() if k != "shard")
            r.update({k: v for k, v in oldrow.items() if k not in r})
            r.update(source_job="1019902", source_shard=oldrow["shard"])
