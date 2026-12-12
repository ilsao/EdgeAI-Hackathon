"""Audit frozen Slurm outputs. Only this analysis and the grader need answer keys."""

import ast
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from report import WORK, load, summarize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results"
MANIFESTS = {
    "dev": ("manifest.json", "highrate_v1/1012881"),
    "A": ("highrate_v1/holdout.json", "highrate_v1/1013034"),
    "B": ("highrate_v1/confirm-set.json", "highrate_v1/1013376"),
    "C": ("highrate_v1/audit-set.json", "highrate_v1/1013212"),
    "D": ("kvzip_stack/fresh.json", "kvzip_stack/1014049"),
}


def read(path):
    return json.loads(path.read_text())


def package(name, stress_job):
    folder = ROOT / "highrate/submissions" / name
    stress = read(WORK / "agnostic" / stress_job / "stress.json")
    assert {p.name for p in folder.iterdir() if p.is_file()} == {
        "compress.py",
        "assets.pt",
    }
    sizes = {}
    for filename, limit in (("compress.py", 1), ("assets.pt", 100)):
        data = (folder / filename).read_bytes()
        assert len(data) <= limit * 2**20
        assert hashlib.sha256(data).hexdigest() == stress["sha256"][filename]
        sizes[filename] = len(data)
    source = (folder / "compress.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    allowed = set(sys.stdlib_module_names) | {"torch", "transformers"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module.split(".")[0] in allowed
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] in allowed for alias in node.names)
    assert "__import__" not in source and "import_module" not in source
    assert any(
        isinstance(node, ast.ClassDef) and node.name == "KVCompressor"
        for node in tree.body
    )
    return {"file_bytes": sizes, "audit_job": stress_job, **stress}


def matches(pred, answers):
    text = " ".join(pred.casefold().split())
    choices = [" ".join(a.casefold().split()) for a in answers if a.strip()]
    return int(text in choices), int(any(a in text for a in choices))


def paired_interval(rows):
    # Resample questions within each split and task, keeping both scores paired.
    rng = np.random.default_rng(31577)
    strata = {}
    for row in rows:
        strata.setdefault((row["split"], row["task"]), []).append(
            (row["arms"]["codec"]["score"], row["ref"])
        )
    totals = np.zeros((10000, 2))
    for pairs in strata.values():
        picks = rng.integers(len(pairs), size=(len(totals), len(pairs)))
        totals += np.asarray(pairs)[picks].sum(axis=1)
    return (
        np.percentile(100 * totals[:, 0] / totals[:, 1], [2.5, 97.5]).round(2).tolist()
    )


def summary(rows):
    data = summarize(rows, "codec")
    data["distinct_prefixes"] = len({r["sha"] for r in rows})
    data["ratio"] = data["raw"] / data["size"]
    data["performance"] = (
        100
        * sum(r["arms"]["codec"]["score"] for r in rows)
        / sum(r["ref"] for r in rows)
    )
    if all(row["split"] != "dev" for row in rows):
        data["paired_ci95"] = paired_interval(rows)
    data["min_ratio"] = min(r["raw"] / r["arms"]["codec"]["bytes"] for r in rows)
    data["limits"] = [min(r["cut"] for r in rows), max(r["cut"] for r in rows)]
    for label in ("exact", "contains"):
        data[label] = [sum(r[t + label] for r in rows) for t in ("", "bf16_")]
    return data


def main():
    # Source jobs can be replaced for a full rerun without changing evaluation code.
    ids = sys.argv[1:]
    assert len(ids) == 11
    (
        base,
        sweep,
        first,
        dev,
        second,
        third,
        check1,
        trial,
        confirm,
        check2,
        report_job,
    ) = ids
    out = {
        "packages": {
            "agnostic100": package("agnostic100", check1),
            "records": package("records", check2),
        },
        "log": "logs/slurm/slurm-<job>_<shard>.out",
        "report_job": report_job,
    }
    out["jobs"] = {
        "baseline": base,
        "pilot": sweep,
        "A": first,
        "dev": dev,
        "B": second,
        "C": third,
        "agnostic100_verify": check1,
        "records_dev": trial,
        "records_ABCD": confirm,
        "records_verify": check2,
        "finalize": report_job,
    }
    out["pilot"] = {}
    anchor = {r["id"]: r for r in load(dev)}
    assert len(anchor) == 98 and all(x["historic"] == x["ref"] for x in anchor.values())
    for job in (base, sweep):
        rows = load(job)
        assert len(rows) == 98 and {r["id"] for r in rows} == set(anchor)
        out["pilot"][job] = {arm: summarize(rows, arm) for arm in rows[0]["arms"]}
        if job == sweep:
            for r in rows:
                item = anchor[r["id"]]["arms"]["agnostic100"]
                control = r["arms"]["scale88d"]
                assert all(item[k] == control[k] for k in ("bytes", "pred", "score"))
    out["dev_reproduced"] = len(anchor)
    sources = {}
    answers = {}
    references = {k: v["reference"] for k, v in anchor.items()}
    for split, (manifest, refdir) in MANIFESTS.items():
        for row in read(WORK / manifest):
            key = row["id"]
            if split == "dev" and key not in anchor:
                continue
            assert key not in answers
            answers[key] = row["answers"]
            sources[key] = split
        if split != "dev":
            for path in (WORK / refdir).glob("*.json"):
                for row in read(path):
                    references[row["id"]] = row["reference"]
    assert len(answers) == 498
    grouped = {}
    samples = []
    for codec, jobs in {
        "agnostic100": [
            (dev, "agnostic100"),
            (first, "scale88d"),
            (second, "agnostic100"),
            (third, "agnostic100"),
        ],
        "records": [(trial, "records"), (confirm, "records")],
    }.items():
        rows = []
        for job, arm in jobs:
            for r in load(job):
                item = r["arms"][arm]
                assert sources[r["id"]] == r["split"]
                assert 4096 <= r["cut"] <= 16384 and r["raw"] == 147456 * r["cut"]
                assert item["bytes"] <= 2 * r["raw"]
                r["exact"], r["contains"] = matches(item["pred"], answers[r["id"]])
                r["bf16_exact"], r["bf16_contains"] = matches(
                    references[r["id"]], answers[r["id"]]
                )
                r["arms"] = {"codec": item}
                rows.append(r)
                samples.append(
                    {
                        "codec": codec,
                        "job": job,
                        **{
                            k: r[k]
                            for k in (
                                "id",
                                "split",
                                "task",
                                "sha",
                                "cut",
                                "raw",
                                "ref",
                                "exact",
                                "bf16_exact",
                                "contains",
                                "bf16_contains",
                            )
                        },
                        **{
                            k: item[k]
                            for k in ("bytes", "score", "enc", "dec", "seconds", "peak")
                        },
                    }
                )
        expected = 398 if codec == "agnostic100" else 498
        assert len(rows) == len({r["id"] for r in rows}) == expected
        # Distinct questions in development can refer to the same article.
        # All validation prefixes must be new and unique across cohorts.
        dev_hashes = {r["sha"] for r in rows if r["split"] == "dev"}
        held_hashes = [r["sha"] for r in rows if r["split"] != "dev"]
        assert not dev_hashes.intersection(held_hashes)
        assert len(held_hashes) == len(set(held_hashes))
        prefix_bytes = {}
        for sample in rows:
            size = sample["arms"]["codec"]["bytes"]
            assert prefix_bytes.setdefault(sample["sha"], size) == size
        grouped[codec] = {r["id"]: r for r in rows}
        splits = {}
        for split in MANIFESTS:
            batch = [r for r in rows if r["split"] == split]
            if batch:
                assert len(batch) == (98 if split == "dev" else 100)
                splits[split] = summary(batch)
        splits["ABC"] = summary([r for r in rows if r["split"] in "ABC"])
        if codec == "records":
            splits["ABCD"] = summary([r for r in rows if r["split"] != "dev"])
        splits["all"] = summary(rows)
        out[codec] = splits
    delta = {}
    for key, r in grouped["agnostic100"].items():
        other = grouped["records"][key]
        assert all(other[k] == r[k] for k in ("ref", "raw", "sha", "task"))
        a, b = [sample["arms"]["codec"] for sample in (r, other)]
        entry = delta.setdefault(r["task"], {"n": 0, "changed": 0, "points": 0.0})
        entry["n"] += 1
        entry["changed"] += int(a["pred"] != b["pred"])
        entry["points"] += b["score"] - a["score"]
    out["paired_difference"] = delta
    by_task = {}
    for r in grouped["records"].values():
        if r["split"] != "dev":
            by_task.setdefault(r["task"], []).append(r)
    out["records_heldout_tasks"] = {
        task: summarize(batch, "codec") for task, batch in by_task.items()
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(out, indent=2) + "\n")
    with (OUT / "samples.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=samples[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(samples)
    for name in grouped:
        for split, r in out[name].items():
            print(
                name,
                split,
                r["n"],
                r["ratio"],
                r["performance"],
                r["max_s"],
                r["timeouts"],
                r["exact"],
                r["contains"],
            )


if __name__ == "__main__":
    main()
