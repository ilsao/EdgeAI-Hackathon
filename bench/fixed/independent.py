"""Independent post-release integrity and fragment-overlap checks. Never selects cases or versions."""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "blend"))
sys.path.insert(0, str(here.parent / "transfer"))
from frozen import WORK, context_hash, source
from overlap import signatures


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    out = here / "results"
    release = read(out / "final.json")
    bundle = here.parents[1] / "highrate/submissions/final"
    assert release["sha256"] == {p.name: digest(p) for p in bundle.iterdir()}
    report = {"job": os.environ["SLURM_ARRAY_JOB_ID"], "sha256": release["sha256"]}
    dev = set()
    ratios = []
    ids = set()
    documents = set()
    for name in ("dev", "validation"):
        path = here / f"{name}.json"
        assert digest(path) == release["cohorts"][name]["sha256"]
        manifest = read(path)
        records = {r["id"]: r for r in manifest}
        assert len(records) == len(manifest) == release[name]["n"]
        assert ids.isdisjoint(records)
        ids.update(records)
        articles = source(manifest, ("context",))
        for item in manifest:
            article = articles[item["id"]]
            h = context_hash(article)
            assert h == item["context_sha256"] and h not in documents
            documents.add(h)
            sig = signatures(article["context"])
            if name == "dev":
                dev.update(sig)
            else:
                ratios.append(len(sig & dev) / len(sig))
        folder = WORK / "fixed" / release[name + "_job"]
        files = [folder / f"{i}.json" for i in range(16)]
        cases = []
        for i, p in enumerate(files):
            for r in read(p):
                expected = records.pop(r["id"])
                assert expected["shard"] == i and all(
                    r[k] == v for k, v in expected.items()
                )
                assert 4096 <= r["cut"] < r["length"] <= 16384
                assert r["raw"] == 147456 * r["cut"] and 0 < r["size"] <= 2 * r["raw"]
                assert (
                    r["seconds"] <= 60
                    and math.isfinite(r["base"])
                    and math.isfinite(r["pred"])
                )
                cases.append(r)
        assert not records
        base = math.fsum(r["base"] for r in cases)
        pred = math.fsum(r["pred"] for r in cases)
        ratio = sum(r["raw"] for r in cases) / sum(r["size"] for r in cases)
        performance = 100 * pred / base
        for k, v in (
            ("base", base),
            ("pred", pred),
            ("ratio", ratio),
            ("performance", performance),
        ):
            assert math.isclose(v, release[name][k], abs_tol=1e-10, rel_tol=0)
        report[name] = {
            "n": len(cases),
            "performance": performance,
            "ratio": ratio,
            "contest_eligible_locally": performance >= 95,
            "local_96": performance >= 96,
            "above_screenshot_ratio": round(ratio, 2) > 173.43,
            "shard_hashes_sha256": hashlib.sha256(
                "".join(digest(p) for p in files).encode()
            ).hexdigest(),
        }
    report["validation_fragment_overlap_with_dev"] = {
        "bytes_per_sample": 256,
        "validation_articles": len(ratios),
        "any_match": sum(x > 0 for x in ratios),
        "over_ten_percent": sum(x > 0.1 for x in ratios),
        "over_half": sum(x > 0.5 for x in ratios),
    }
    assert {p.name: digest(p) for p in bundle.iterdir()} == release["sha256"]
    print(json.dumps(report, indent=2))
    (out / "independent.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    audit()
