"""Audit all packets, then compare paired scores against the frozen references."""

import sys
from collections import defaultdict

import numpy as np
from validation import (
    BENCH,
    DIGEST,
    HERE,
    REFERENCE,
    WORK,
    directory,
    locked,
    read,
    save,
    sha,
    submission,
)

sys.path.insert(0, str(REFERENCE))
from balance import shards

sys.path.insert(0, str(BENCH / "fresh174"))
from report import paired, samples

OUT = HERE / "results"
BASE = BENCH / "spectrum197/results"
BASE_INDEX = BASE / "1026715-shards.json"
STAGES = ("pre", "compress", "dump", "load", "restore")


def reference(suite, mode):
    """Match every BF16 score to the baseline already used by the fixed protocol."""
    field = "id" if suite == "rate174" else "key"
    old = {r[field]: r for r in shards(suite) if r["mode"] == mode}
    checksums = read(BASE / "audit.json")["checksums"]
    result = {}
    entries = read(BASE_INDEX)[suite]
    assert len(entries) == 16
    for i, entry in enumerate(entries):
        assert entry["job"] == "1026714" and entry["index"] == i
        path = WORK / suite / entry["job"] / f"{i}.json"
        assert sha(path.read_bytes()) == entry["sha256"]
        data = read(path)
        if suite == "fresh174":
            assert data["models"] == {"spectrum197": checksums}
            assert data["plan_sha256"] == DIGEST
            data = data["items"]
        for row in data:
            if row["mode"] != mode:
                continue
            key = row[field]
            prior = old.pop(key)
            assert row["raw"] == prior["raw"] and row["n"] == prior["n"]
            if suite == "rate174":
                assert row["lock"] == checksums and row["task"] == prior["task"]
                assert row["base"] == prior["base"]
            else:
                answers = row["bf16"]["answers"]
                fixed = prior["bf16"]["answers"]
                assert set(answers) == set(fixed)
                assert all(answers[k]["score"] == fixed[k]["score"] for k in answers)
            result[key] = row
    assert not old
    return result


def timing(packets):
    stages = []
    for packet in packets:
        shared = {k: packet[k] for k in STAGES}
        for answer in packet["answers"].values():
            stages.append(dict(**shared, decode=answer["decode"]))
    totals = [sum(s.values()) for s in stages]
    slowest = max(totals)
    return {
        "max_time": slowest,
        "margin_s": 60 - slowest,
        "mean_time": float(np.mean(totals)),
        "p95_time": float(np.percentile(totals, 95)),
        "timeouts": sum(t > 60 for t in totals),
        "stage_max_s": {k: max(s[k] for s in stages) for k in stages[0]},
        "slowest_stages_s": stages[totals.index(slowest)],
    }


def storage(packets):
    """Each serialized document counts once, even when multiple questions share it."""
    raw = sum(p["raw"] for p in packets)
    size = sum(p["size"] for p in packets)
    visible = sum(p["visible"] for p in packets)
    positions = sum(36 * 8 * p["n"] for p in packets)
    baseline = sum(p["spectrum197_size"] for p in packets)
    peak = max(max(p["encode_peak"], p["decode_peak"]) for p in packets)
    sparse = [p for p in packets if "mixed" in p["actions"]]
    dense = [p for p in packets if "pq" in p["actions"]]
    mixed = [sum(p["actions"]["mixed"][i] for p in sparse) for i in range(3)]
    merged = sum(p["actions"]["merged"] for p in sparse)
    assert visible == sum(mixed) + merged + 288 * (
        len(sparse) + sum(p["n"] for p in dense)
    )
    return {
        "sparse_packets": len(sparse),
        "sparse_2_4_8_rows": mixed,
        "merged_rows": merged,
        "dense_pq_rows": sum(p["actions"]["pq"] for p in dense),
        "dense_direct": sum(p["actions"]["direct"] for p in dense),
        "packets": len(packets),
        "raw": raw,
        "size": size,
        "ratio": raw / size,
        "spectrum197_size": baseline,
        "spectrum197_ratio": raw / baseline,
        "ratio_delta": raw / size - raw / baseline,
        "minimum": min(p["raw"] / p["size"] for p in packets),
        "visible": visible,
        "positions": positions,
        "visible_fraction": visible / positions,
        "peak_gib": peak / 2**30,
    }


def scores(items, metric):
    # The original bootstrap resamples documents within tasks, with shared draws.
    _, bf, prior, candidate = samples(
        items, ["bf_" + metric, "prior_" + metric, metric]
    )
    valid = bf > 0
    assert valid[0]
    return {
        "n": len(items),
        "bf16": float(bf[0]),
        "score": float(candidate[0]),
        "performance": paired(100 * candidate[valid] / bf[valid]),
        "spectrum197_score": float(prior[0]),
        "spectrum197_performance": float(100 * prior[0] / bf[0]),
        "pp_vs_spectrum197": paired(100 * (candidate - prior)[valid] / bf[valid]),
        "wins_vs_spectrum197": sum(r[metric] > r["prior_" + metric] for r in items),
        "losses_vs_spectrum197": sum(r[metric] < r["prior_" + metric] for r in items),
        "wins_vs_bf16": sum(r[metric] > r["bf_" + metric] for r in items),
        "losses_vs_bf16": sum(r[metric] < r["bf_" + metric] for r in items),
    }


def collect(name, mode, job, locks):
    dest = directory(name, job, mode)
    assignment = read(REFERENCE / "balance.json")[mode]["assignment"]
    packets, digests, times = [], [], []
    for rank in range(16):
        path = dest / f"{rank}.json"
        part = read(path)
        assert part["locks"] == locks["evaluated"]
        assert (part["job"], part["rank"], part["mode"]) == (job, rank, mode)
        for suite, allocation in assignment.items():
            actual = [p["key"] for p in part["packets"] if p["suite"] == suite]
            assert sorted(actual) == sorted(
                k for k, v in allocation.items() if v == rank
            )
        packets.extend(part["packets"])
        digests.append(sha(path.read_bytes()))
        times.append(part["elapsed"])
    return packets, digests, times


def report(name, mode, job, docs, locks):
    packets, digests, times = collect(name, mode, job, locks)
    lb = reference("rate174", mode)
    ext = reference("fresh174", mode)
    assert set(lb) == {r["id"] for r in read(BENCH / "fixed/validation.json")}
    expected = {k for k, r in docs.items() if mode == "delayed" or not r["bucket"]}
    groups, sets = defaultdict(list), defaultdict(list)
    for p in packets:
        key = p["key"]
        assert p["suite"] in ("lb", "ext")
        local = p["suite"] == "lb"
        ref = (lb if local else ext).pop(key)
        assert p["n"] == ref["n"] and p["raw"] == ref["raw"] == p["n"] * 147456
        assert 0 < p["size"] <= 2 * p["raw"] and 0 <= p["visible"] <= 288 * p["n"]
        if local:
            assert list(p["answers"]) == [key]
            tag = "longbench_" + mode
        else:
            assert set(p["answers"]) == set(ref["bf16"]["answers"])
            tag = (
                "ruler"
                if docs[next(iter(p["answers"]))]["bucket"]
                else "quality_" + mode
            )
        sets[tag].append(p)
        p["spectrum197_size"] = (ref["versions"]["test"] if local else ref["spectrum197"])[
            "size"
        ]
        for qid, answer in p["answers"].items():
            row = dict(score=answer["score"])
            assert 0 <= row["score"] <= 1
            if local:
                base = ref["base"]
                prior = ref["versions"]["test"]["score"]
                row.update(
                    doc=key,
                    task=ref["task"],
                    bf_score=base["lb"],
                    prior_score=prior["lb"],
                )
                for metric in ("contains", "exact"):
                    row[metric] = answer[metric]
                    row["bf_" + metric] = base[metric]
                    row["prior_" + metric] = prior[metric]
            else:
                expected.remove(qid)
                spec = docs[qid]
                assert key == spec["doc" if mode == "delayed" else "id"]
                assert p["n"] == spec["cut" if mode == "delayed" else "length"]
                row.update(
                    doc=spec["doc"],
                    task=spec["task"],
                    bf_score=ref["bf16"]["answers"][qid]["score"],
                    prior_score=ref["spectrum197"]["answers"][qid]["score"],
                )
            groups[tag].append(row)
    assert not expected and not lb and not ext
    base = read(BASE / "audit.json")
    results = {}
    for tag, items in groups.items():
        stats = scores(items, "score")
        stats.update(**storage(sets[tag]), **timing(sets[tag]))
        assert stats["n"] == base[tag]["n"]
        assert abs(stats["bf16"] - base[tag]["base"]) < 1e-6
        assert abs(stats["spectrum197_score"] - base[tag]["score"]) < 1e-6
        assert abs(stats["spectrum197_ratio"] - base[tag]["ratio"]) < 1e-6
        if tag.startswith("longbench"):
            for metric in ("contains", "exact"):
                stats[metric] = scores(items, metric)
        results[tag] = stats
        print(tag, stats["performance"], stats["ratio"], stats["visible_fraction"])
    output = dict(
        job=job,
        name=name,
        mode=mode,
        locks=locks["evaluated"],
        spectrum197_hashes=locks["baseline"],
        shards=digests,
        shard_times=times,
        baseline="spectrum197",
        source="1026714",
        groups=results,
        n=sum(map(len, groups.values())),
        **storage(packets),
        **timing(packets),
    )
    assert output["n"] == (1108 if mode == "delayed" else 980)
    assert output["packets"] == (853 if mode == "delayed" else 980)
    save(OUT / f"{name}-{mode}.json", output)
    return output, packets


def main(name, delayed, prompt):
    assert (delayed, prompt) != ("-", "-")
    _, rows, locks = locked(name)
    docs = {r["id"]: r for r in rows}
    checked = read(BASE / "audit.json")["checksums"]
    assert checked == submission("spectrum197")
    locks = dict(
        evaluated=locks, baseline=dict(**checked, shards=sha(BASE_INDEX.read_bytes()))
    )
    reports, packets = {}, []
    for mode, job in (("delayed", delayed), ("prompt", prompt)):
        if job != "-":
            reports[mode], data = report(name, mode, job, docs, locks)
            packets.extend(data)
    if len(reports) == 2:
        groups = {k: v for r in reports.values() for k, v in r["groups"].items()}
        joint = dict(
            name=name,
            locks=locks["evaluated"],
            spectrum197_hashes=locks["baseline"],
            baseline="spectrum197",
            jobs={"delayed": delayed, "prompt": prompt},
            n=sum(r["n"] for r in reports.values()),
            groups=groups,
            **storage(packets),
            **timing(packets),
        )
        assert joint["n"] == 2088 and joint["packets"] == 1833
        base = read(BASE / "risk.json")
        assert joint["raw"] == base["raw"] and joint["spectrum197_size"] == base["size"]
        save(OUT / f"{name}-combined.json", joint)
        print("all packets", joint["ratio"], joint["visible_fraction"])


if __name__ == "__main__":
    main(*sys.argv[1:])
