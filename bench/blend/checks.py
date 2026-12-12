"""Enforce the precommitted, synthetic-only criteria for a new delayed-query evaluation."""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "broad"))
from report import aggregate, root

here = Path(__file__).resolve().parent
results = here / "results"
results.mkdir(exist_ok=True)
dev = ("1018766", "1018767")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def collect(job, count):
    data = [
        r for i in range(16) for r in json.loads((root / job / f"{i}.json").read_text())
    ]
    assert len(data) == count and all(set(r) == set(data[0]) for r in data)
    return data


def parity(job):
    winner = json.loads((results / "choice.json").read_text())["winner"]
    a, b = collect("1018767", 32), collect(job, 32)
    diff = {}
    for k in ("size", "raw", "tv", "kl", "first", "agree"):
        errors = []
        for r, s in zip(a, b, strict=True):
            u, v = r[winner][k], s["blend"][k]
            errors.append(
                max(abs(x - y) for x, y in zip(u, v, strict=True))
                if isinstance(u, list)
                else abs(u - v)
            )
        diff[k] = max(errors)
    write(
        results / "parity.json",
        {"job": job, "original_job": "1018767", "n": len(a), "max_error": diff},
    )
    print("parity", diff)
    return max(diff.values()) == 0


def check():
    same = parity(sys.argv[1])
    if len(sys.argv) == 2:
        return
    fresh, short = sys.argv[2:]
    reports = {"new_genres": aggregate(fresh), "short": aggregate(short)}
    tests = collect(short, 80)
    fresh_rows = collect(fresh, 48)
    assert all(set(r) == {"latent", "blend", "blend100"} for r in tests + fresh_rows)
    for name, v in reports["short"].items():
        for metric in ("correct", "base"):
            v[metric] = sum(r[name][metric] for r in tests)
        v["relative"] = 100 * v["correct"] / v["base"]
    for t in tests:
        assert len({v["base"] for v in t.values()}) == 1
    kl_drop = (
        1 - reports["new_genres"]["blend"]["kl"] / reports["new_genres"]["latent"]["kl"]
    )
    short_diff = (
        reports["short"]["blend"]["correct"] - reports["short"]["latent"]["correct"]
    )
    locks = {}
    for name, j in (("blend", "1018810"), ("blend100", "1018812")):
        folder = here.parent / name
        locks[name] = json.loads((folder / "freeze.json").read_text())
        for k, v in locks[name].items():
            assert (
                hashlib.sha256(
                    (here.parents[1] / "highrate/submissions" / name / k).read_bytes()
                ).hexdigest()
                == v
            )
        stress = json.loads((root.parent / name / j / "stress.json").read_text())
        assert stress["sha256"] == locks[name]
        for n in ("4096", "8193", "16384"):
            assert stress[n]["ratio"] > (173.43 if name == "blend" else 100)
            assert stress[n]["total_s"] <= 60
        (folder / "results").mkdir(exist_ok=True)
        write(folder / "results/stress.json", stress)
    write(results / "development.json", {j: aggregate(j) for j in dev})
    reports.update(
        sha256=locks,
        parity_job=sys.argv[1],
        new_genres_job=fresh,
        short_job=short,
        kl_drop=kl_drop,
        short_diff=short_diff,
    )
    reports["pass"] = same and kl_drop >= 0.15 and short_diff >= -7
    write(results / "checks.json", reports)
    print("KL reduction", kl_drop, "delta", short_diff, "pass", reports["pass"])
    for k, v in reports["short"].items():
        print(k, v["correct"], v["base"], v["relative"], reports["new_genres"][k]["kl"])
    assert reports["pass"], "Do not evaluate LongBench with these candidates"


if __name__ == "__main__":
    check()
