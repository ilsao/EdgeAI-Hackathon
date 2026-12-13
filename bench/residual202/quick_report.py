"""Check the 1,108 delayed answers before launching any complete-prompt work."""

import json
import sys

import numpy as np
from balance import ROOT
from settings import JOB, sha
from validation import DIGEST, HERE, locked, read

sys.path.insert(0, str(HERE.parent / "fresh174"))
from report import paired, samples


def save(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def report(mode):
    _folder, rows, name, locks = locked()
    fixed = read(HERE.parent / "fixed/validation.json")
    docs = {r["id"]: r for r in rows}
    schedule = read(HERE / "balance.json")[mode]
    dest = ROOT / "fastval" / JOB / mode
    assigned = schedule["assignment"]
    data = {"lb": [], "ext": []}
    times = []
    digests = []
    for i in range(16):
        path = dest / f"{i}.json"
        digests.append(sha(path.read_bytes()))
        j = read(path)
        assert (
            j["mode"] == mode
            and j["locks"] == locks
            and j["plan_sha256"] == DIGEST
            and j["rank"] == i
        )
        times.append(j["elapsed"])
        for suite, content in data.items():
            field = "id" if suite == "lb" else "key"
            ids = [r[field] for r in j[suite]]
            assert sorted(ids) == sorted(
                k for k, v in assigned[suite].items() if v == i
            )
            content.extend(j[suite])
    assert {r["id"] for r in data["lb"]} == {r["id"] for r in fixed}
    output = {
        "job": JOB,
        "name": name,
        "locks": locks,
        "shards": digests,
        "shard_times": times,
        "source": "fusion200",
        "groups": {},
    }
    group = "longbench_" + mode
    metrics = {group: [], "quality_" + mode: []}
    if mode == "delayed":
        metrics["ruler"] = []
    lens = {k: [] for k in metrics}
    expected = {r["id"] for r in rows if mode == "delayed" or not r["bucket"]}
    for r in data["lb"]:
        assert r["mode"] == mode and r["lock"] == locks[name]
        v = r["versions"]["test"]
        elapsed = r["pre"] + sum(
            v[k] for k in ("compress", "load", "dump", "restore", "decode")
        )
        metrics[group].append(
            {
                "doc": r["id"],
                "task": r["task"],
                "bf16": r["base"]["lb"],
                name: v["score"]["lb"],
                "time": elapsed,
            }
        )
        lens[group].append((r["raw"], v["size"], r["peak"]))
    for r in data["ext"]:
        assert r["mode"] == mode
        v = r[name]
        assert set(r["bf16"]["answers"]) == set(v["answers"])
        for k, a in v["answers"].items():
            expected.remove(k)
            spec = docs[k]
            category = "ruler" if spec["bucket"] else "quality_" + mode
            assert (
                r["key"] == spec["doc" if mode == "delayed" else "id"]
                and r["n"] == spec["cut" if mode == "delayed" else "length"]
            )
            elapsed = r["pre"] + v["compress"] + v["restore"] + a["decode"]
            metrics[category].append(
                {
                    "doc": spec["doc"],
                    "task": spec["task"],
                    "bf16": r["bf16"]["answers"][k]["score"],
                    name: a["score"],
                    "time": elapsed,
                }
            )
        lens[category].append(
            (r["raw"], v["size"], max(r["encode_peak"], r["decode_peak"]))
        )
    assert not expected
    history = read(HERE.parent / "fusion200/results/history.json")["groups"]
    base = read(HERE.parent / "spectrum197/results/audit.json")
    previous = read(HERE.parent / "refine198/results/audit.json")
    for key, items in metrics.items():
        _, bf, score = samples(items, ["bf16", name])
        assert abs(bf[0] - base[key]["base"]) < 1e-6 and len(items) == base[key]["n"]
        values = paired(100 * score[bf > 0] / bf[bf > 0])
        record = history[key]
        best = max([record["fusion200"], *record["previous"].values()])
        raw, size, peak = zip(*lens[key], strict=True)
        total = [i["time"] for i in items]
        output["groups"][key] = {
            "n": len(items),
            "packets": len(raw),
            "score": float(score[0]),
            "bf16": float(bf[0]),
            "performance": values,
            "ratio": sum(raw) / sum(size),
            "minimum": min(a / b for a, b in zip(raw, size, strict=True)),
            "max_time": max(total),
            "mean_time": float(np.mean(total)),
            "p95_time": float(np.percentile(total, 95)),
            "peak_gib": max(peak) / 2**30,
            "best": best,
            "pp_vs_best": values["estimate"] - best,
            "pp_vs_refine": values["estimate"] - previous[key]["performance"],
            "pp_vs_spectrum": values["estimate"] - base[key]["performance"],
        }
    raw, size, _ = zip(*(x for v in lens.values() for x in v), strict=True)
    output.update(
        raw=sum(raw),
        size=sum(size),
        ratio=sum(raw) / sum(size),
        packets=len(raw),
        n=sum(len(v) for v in metrics.values()),
    )
    assert output["n"] == (1108 if mode == "delayed" else 980)
    assert output["packets"] == (853 if mode == "delayed" else 980)
    output["breakthrough"] = all(
        v["pp_vs_best"] > 1e-9 and v["minimum"] >= 175 and v["max_time"] < 60
        for v in output["groups"].values()
    )
    print(output["groups"], output["ratio"], output["breakthrough"])
    save(
        HERE / "results" / ("agnostic.json" if mode == "delayed" else "aware.json"),
        output,
    )
    if mode == "prompt":
        assert read(HERE / "results/agnostic.json")["breakthrough"]
        delay = read(HERE / "results/agnostic.json")
        assert delay["locks"] == locks and delay["job"] == JOB
        for i in range(16):
            path = ROOT / "fastval" / JOB / "delayed" / f"{i}.json"
            assert sha(path.read_bytes()) == delay["shards"][i]
            rec = read(path)
            assert rec["locks"] == locks
            for k, values in data.items():
                values.extend(rec[k])
        lb = {r["id"]: r["shard"] for r in fixed}
        for i in range(16):
            ext = [
                r
                for r in data["ext"]
                if docs[next(iter(r[name]["answers"]))]["shard"] == i
            ]
            for suite, out in [
                ("rate174", [r for r in data["lb"] if lb[r["id"]] == i]),
                ("fresh174", {"plan_sha256": DIGEST, "models": locks, "items": ext}),
            ]:
                directory = ROOT / suite / JOB
                directory.mkdir(exist_ok=True, parents=True)
                save(directory / f"{i}.json", out)


if __name__ == "__main__":
    report(sys.argv[1])
