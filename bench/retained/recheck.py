"""Check all saved shards against the fixed plan and independently recompute 202."""

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "residual202"
OLD = HERE.parent / "refine198/results"
sys.path.insert(0, str(BASE))
from compare_reference import diff
from validation import DIGEST, locked

WORK = Path(os.environ["KV_WORK"])
JOB = os.environ["SLURM_JOB_ID"]


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    summary = read(BASE / "results/agnostic.json")
    assert JOB == "1027631" and summary["job"] == JOB + "-202"
    _folder, spec, name, locks = locked()
    assert summary["locks"] == locks
    docs = {r["id"]: r for r in spec}
    plan = read(BASE / "balance.json")["delayed"]["assignment"]
    previous = read(OLD / "1026929-shards.json")
    ref = {"lb": {}, "ext": {}}
    for suite, kind, idx in (("rate174", "lb", "id"), ("fresh174", "ext", "key")):
        for entry in previous[suite]:
            file = WORK / suite / entry["job"] / (str(entry["index"]) + ".json")
            assert sha(file) == entry["sha256"]
            rows = read(file)
            if kind == "ext":
                rows = rows["items"]
            for row in rows:
                if row["mode"] == "delayed":
                    assert row[idx] not in ref[kind]
                    ref[kind][row[idx]] = row
        assert set(plan[kind]) == set(ref[kind])
    groups = {k: [] for k in ("longbench_delayed", "ruler", "quality_delayed")}
    raw = size = packets = 0
    observed = set()
    old = read(OLD / "audit.json")
    for sh in range(16):
        file = WORK / "fastval" / summary["job"] / "delayed" / f"{sh}.json"
        assert sha(file) == summary["shards"][sh]
        data = read(file)
        assert (
            data["rank"] == sh
            and data["locks"] == locks
            and data["plan_sha256"] == DIGEST
        )
        log = (
            ROOT / f"logs/slurm/slurm-{JOB}-017-validate202-rank{sh}.out"
        ).read_text()
        grades = re.findall(r"^graded (\d+) (\d+) ", log, re.MULTILINE)
        assert grades == [(str(len(data["lb"])), str(len(data["ext"])))]
        assert (
            log.index("graded ")
            < log.index("End Time:")
            < log.index("/env/bin/python: No such file or directory")
        )
        for mode in ("encode", "decode"):
            lines = re.findall(
                r"^" + mode + r" (ext|lb) (\d+) (\d+) ", log, re.MULTILINE
            )
            assert lines == [
                (kind, str(i), str(r["n"]))
                for kind in ("lb", "ext")
                for i, r in enumerate(data[kind])
            ]
        for kind, key in (("lb", "id"), ("ext", "key")):
            for row in data[kind]:
                k = row[key]
                assert plan[kind][k] == sh and row["mode"] == "delayed"
                prev = ref[kind].pop(k)
                assert (
                    row["n"] == prev["n"]
                    and row["raw"] == prev["raw"] == 147456 * row["n"]
                )
                v = row["versions"]["test"] if kind == "lb" else row[name]
                assert row["raw"] >= 175 * v["size"] > 0
                raw += row["raw"]
                size += v["size"]
                packets += 1
                if kind == "lb":
                    assert (
                        row["base"] == prev["base"]
                        and row["lock"] == locks[name]
                        and prev["lock"] == old["checksums"]
                    )
                    groups["longbench_delayed"].append(
                        {
                            "doc": k,
                            "task": row["task"],
                            "bf16": row["base"]["lb"],
                            "refine198": prev["versions"]["test"]["score"]["lb"],
                            name: v["score"]["lb"],
                        }
                    )
                else:
                    for q, answer in v["answers"].items():
                        s = docs[q]
                        assert (
                            q not in observed and s["doc"] == k and s["cut"] == row["n"]
                        )
                        observed.add(q)
                        bf = row["bf16"]["answers"][q]["score"]
                        assert prev["bf16"]["answers"][q]["score"] == bf
                        groups["ruler" if s["bucket"] else "quality_delayed"].append(
                            {
                                "doc": k,
                                "task": s["task"],
                                "bf16": bf,
                                "refine198": prev["refine198"]["answers"][q]["score"],
                                name: answer["score"],
                            }
                        )
    assert observed == set(docs) and not any(ref.values())
    assert (
        raw == summary["raw"]
        and size == summary["size"]
        and packets == summary["packets"] == 853
    )
    checks = {}
    for k, items in groups.items():
        items.sort(key=lambda r: (r["task"], r["doc"]))
        x = diff(items)
        assert x["n"] == summary["groups"][k]["n"]
        for val, expect in (
            (x["base"], old[k]["base"]),
            (100 * x["refine198"] / x["base"], old[k]["performance"]),
            (x[name], summary["groups"][k]["score"]),
        ):
            assert math.isclose(val, expect, abs_tol=1e-8)
        checks[k] = x
    rows = sorted(groups["longbench_delayed"], key=lambda r: r["doc"])
    idx = (
        np.random.default_rng(176604)
        .random((20000, len(rows)), dtype=np.float32)
        .argpartition(29, axis=1)[:, :30]
    )
    den = np.array([x["bf16"] for x in rows])[idx].sum(1)
    risk = {}
    for model in ("refine198", name):
        total = np.array([x[model] for x in rows])[idx].sum(1)
        risk[model] = float(np.mean(100 * total[den > 0] / den[den > 0] < 95))
    out = {
        "job": JOB,
        "sequence": os.environ["KV_SEQUENCE"],
        "verified_shards": 16,
        "verified_packets": packets,
        "verified_scores": sum(map(len, groups.values())),
        "sha256": sha(BASE / "results/agnostic.json"),
        "paired": checks,
        "below95_longbench_30": risk,
    }
    print(out)
    (BASE / "results/recheck.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    verify()
