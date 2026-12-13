"""Embed selected fields from the verified aggregate reports in an offline viewer."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
VERSIONS = ("final", "fit176", "sentry192", "spectrum197", "jointkv")
V13 = ("v13_r180", "v13_exact", "v13_joint")
METRICS = ("exact", "contains", "normalized", "f1")
FIELDS = ("bf16", "score", "performance", "retention", "retained", "bf16_correct", "gains", "losses")


def select(d, keys):
    return {k: d[k] for k in keys}


def groups(raw, names):
    output = {}
    for label, group in raw.items():
        first = group[names[0]]
        output[label] = {
            "n": first["n"],
            "bf16": {m: first[m]["bf16"] for m in METRICS},
            "performance": {
                name: {m: group[name][m]["performance"] for m in METRICS}
                for name in names
            },
        }
    return output


def compact(report, split, family):
    analysis = report["analysis"]
    modes = {}
    v13 = family == "v13"
    names = VERSIONS
    if v13:
        names = V13 if V13[2] in report["submission"] else V13[:2]
        if set(analysis["modes"]) != {"delayed"}:
            raise ValueError("Unexpected v13 mode")
    if report["split"] != split or set(report["submission"]) != set(names):
        raise ValueError(f"Unexpected split or versions in {family}/{split}")
    for mode, data in analysis["modes"].items():
        if mode != "mixed":
            shards = report["shards"] if v13 else report["shards"][mode]
            if sorted(s["rank"] for s in shards) != list(range(16)):
                raise ValueError(f"Incomplete shards for {family}/{split}/{mode}")
        if data["n"] != report["n"] or set(data["versions"]) != set(names):
            raise ValueError(f"Incomplete paired data for {split}/{mode}")
        versions = {}
        for name in names:
            scores = data["overall"][name]
            cost = report["cost"][name] if v13 else report["cost"][mode][name]
            if scores["n"] != data["answers"] or cost["n"] != data["answers"]:
                raise ValueError(f"Unmatched answer count for {split}/{mode}/{name}")
            versions[name] = {
                **select(cost, ("ratio", "max_time")),
                "agreement": scores["agreement"],
                **{m: select(scores[m], FIELDS) for m in METRICS},
            }
        modes[mode] = {
            "answers": data["answers"],
            "versions": versions,
            "metrics": data["distributions"]["observed"]["metrics"],
            "tasks": groups(data["by_task"], names),
            "lengths": groups(data["by_length"], names),
        }
    panel = {
        "n": report["n"],
        "replicates": analysis["protocol"]["bootstrap"]["replicates"],
        "modes": modes,
    }
    if v13:
        exact = report["exact"]
        n = report["n"]
        if (
            (exact["reference"], exact["candidate"]) != V13[:2]
            or exact["n"] != n
            or not all(0 <= exact[k] <= n for k in ("equal_kv", "equal_text"))
        ):
            raise ValueError(f"Unmatched repacking checks for {split}")
        panel["repack"] = select(exact, ("equal_kv", "equal_text", "saved_pct"))
    return panel


def main():
    sections = {}
    manifest = None
    for family, directory in (("v13", HERE.parent / "v13/results"), ("history", OUT)):
        for split in ("dev", "replication"):
            path = directory / f"{split}.json"
            if not path.is_file():
                continue
            report = json.loads(path.read_bytes())
            if manifest is not None and report["manifest"] != manifest:
                raise ValueError("Reports use different manifests")
            manifest = report["manifest"]
            sections.setdefault(family, {})[split] = compact(report, split, family)
    if not sections:
        raise FileNotFoundError("No verified dev or replication reports for v13 or history")
    data = json.dumps(sections, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    template = (HERE / "viewer.html").read_text(encoding="utf-8")
    marker = "__REPORT_DATA__"
    if template.count(marker) != 1:
        raise ValueError("Missing or ambiguous report placeholder")
    dest = OUT / "index.html"
    OUT.mkdir(exist_ok=True)
    dest.write_text(template.replace(marker, data.replace("<", "\\u003c")), encoding="utf-8")
    print(dest, list(sections), dest.stat().st_size)


if __name__ == "__main__":
    main()
