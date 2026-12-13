"""Recheck archived LongBench v1 scores without loading questions or models.

Run with KV_WORK set to the directory containing rate174. The two prompt
conditions share 640 IDs. Each has its own original BF16 scores and lengths.
This historical diagnostic is independent of the new proxy's scoring pipeline.
"""

import hashlib
import json
import math
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
FILES = BENCH.parent / "highrate" / "submissions"
REFERENCE = "1021049"
B, C, MAIN = "fit176", "sentry192", "spectrum197"
JOBS = {B: "1023915", C: "1025858", MAIN: "1026715"}
MODES = ("delayed", "prompt")
METRICS = ("lb", "contains", "exact")
BINS = {"4-8k": (4096, 8192), "8-12k": (8192, 12288), "12-16k": (12288, 16385)}
PANELS = {
    "qa": ("2wikimqa", "hotpotqa", "dureader", "triviaqa"),
    "retrieval": ("passage_retrieval_en", "passage_retrieval_zh"),
    "summary": ("gov_report", "samsum", "vcsum"),
    "code": ("repobench-p",),
    "classification": ("trec", "lsht"),
}

# The fit176 merge predates the repository's machine-readable shard ledgers.
# Preserve lines 4–19 of logs/slurm/slurm-1023915_0.out for clean checkouts.
# Original source jobs are documented in bench/fit176/jobs.txt.
FIT_SHARDS = """
1e33db895e29bd86e3974db88e334b5d6a3dbf90d20fa7ca57c986b1c881989f
cf471bdd8524808677261f63a0a0bacf77e750f4b6e7e6d122b9db8b235faf8d
ae4292fd9733f82f3d0a3ea6045f50a1953a3fd9403e9a77a4a29679f803ac2f
47c39f61fff06b7fddb0446453d49fb69c01e86f886dbc8dfb750e4e3eace5a6
671ccd6c3f24414486e43e452d27d1aa4f8e6514a3a68ac71cb39e025b52dced
90133949d4c19a1417c4ebd6b8c17d4b9918be0e70fbdb31368e67aef0c2a120
07f3656015e4a5daadb6e946a9595cd0eb83a4954e1da91e34475c729abcd947
93820457dc57080d3dd038614d2f500164da00c417c62bdbed8fb593c76c92f5
782510be02e125d56e52ee0e0ae884448d2b0f771ef3aaa83da9523210c46471
a538a6f7052be52b7dc043490b17f5f02ff4d08794648e294e136dcb62d5c6d8
5eb16ed69bd661d3396b35c4669c5c02b3e4740ec9622b420f8ae3359e0a144d
515fb6c1a4822a3d82fe1fbfcb48093ab157a47b2d2cc0e653b8dcd291b647fd
fc1d2aa7eacc9a3c36b3022986cdd3cb558ff31ee3c38f83d05445bcd11de0c9
9351208611ebf94d8235c1e8b1dcb460a2b0f642d10f2bcfa4273c56b9e61004
369b9588bbbcff67d36234b3e549b709621b755b51aebfb5519d5ebe86f6a1bf
3c9de58a681ec085c7b2adedf36523ffec932cdc9e965e3c16ef4f69e5c54953
""".split()


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, source):
    if not condition:
        raise ValueError(f"Historical record failed validation: {source}")


def ledger(name, manifest_hash):
    """Verify both local submission files, the frozen scoring code and cohort."""
    folder = BENCH / name
    lock = read(folder / "locked.json")
    report = read(folder / "results/audit.json")
    job = JOBS[name]
    hashes = read(folder / f"{name}.json")
    check(lock["version"] == report["version"] == name, folder)
    check(lock["sha256"] == hashes == report["checksums"], folder)
    check(set(hashes) == {"compress.py", "assets.pt"}, folder)
    check(report["longbench"] == job, folder)
    for key, expected in hashes.items():
        path = FILES / name / key
        check(digest(path) == expected, path)
    check(lock["files"]["../fixed/validation.json"] == manifest_hash, folder)
    scorer = "../rate174/experiment.py"
    check(digest(folder / scorer) == lock["files"][scorer], scorer)
    if name == B:
        source = ["1023421"] * 14 + ["1023909", "1023901"]
        shards = [
            {"index": i, "job": source[i], "sha256": h}
            for i, h in enumerate(FIT_SHARDS)
        ]
    else:
        shards = read(folder / "results" / f"{job}-shards.json")["rate174"]
    check([s["index"] for s in shards] == list(range(16)), folder)
    return {"job": job, "hashes": hashes, "shards": shards}


def load_run(root, manifest, job, hashes, shards=None):
    """Index by mode and ID. Reject duplicates, missing rows or shifted lengths."""
    records = {}
    actual = []
    for i in range(16):
        path = root / job / f"{i}.json"
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if shards is not None:
            check(sha == shards[i]["sha256"], path)
        actual.append(sha)
        for row in json.loads(data):
            key = mode, uid = row["mode"], row["id"]
            check(key not in records and mode in MODES, (path, key))
            meta = manifest[uid]
            check(row["task"] == meta["task"] and meta["shard"] == i, key)
            n = meta["cut" if mode == "delayed" else "length"]
            check(row["n"] == n and row["raw"] == n * 147456, key)
            check(row["lock"] == hashes, (path, "codec"))
            arm = row["versions"]["test"]
            check(0 < arm["size"] <= row["raw"] * 2, key)
            for score in (row["base"], arm["score"]):
                check(0 <= score["lb"] <= 1, key)
                check(score["contains"] in (0, 1) and score["exact"] in (0, 1), key)
                check(score["exact"] <= score["contains"], key)
            records[key] = row
    check(set(records) == {(m, k) for m in MODES for k in manifest}, job)
    return records, actual


def check_totals(records, report):
    """Reproduce the old size and all three archived numerators and denominators."""
    for mode in MODES:
        rows = [r for (m, _), r in records.items() if m == mode]
        group = report[mode]
        old = group["arms"]["test"]
        arms = [r["versions"]["test"] for r in rows]
        check(len(rows) == group["n"] == 640, mode)
        check(sum(r["raw"] for r in rows) == group["raw"], mode)
        check(sum(a["size"] for a in arms) == old["size"], mode)
        for metric in METRICS:
            base = math.fsum(r["base"][metric] for r in rows)
            pred = math.fsum(a["score"][metric] for a in arms)
            check(abs(base - old[metric]["base"]) < 1e-8, (mode, metric, "base"))
            check(abs(pred - old[metric]["pred"]) < 1e-8, (mode, metric, "pred"))


def load_history(root):
    path = BENCH / "fixed/validation.json"
    manifest_hash = digest(path)
    cohort = read(BENCH / "fixed/cohorts.json")["validation"]
    check(manifest_hash == cohort["sha256"], path)
    rows = read(path)
    manifest = {r["id"]: r for r in rows}
    check(len(manifest) == len(rows) == cohort["n"] == 640, path)
    check({r["task"] for r in rows} == set().union(*PANELS.values()), path)
    frozen = read(BENCH / "rate174/adaptive174.json")
    ref, sha = load_run(root, manifest, REFERENCE, frozen)
    check_totals(ref, read(BENCH / "rate174/results" / f"{REFERENCE}.json"))
    history = {
        "manifest_sha256": manifest_hash,
        "scorer_sha256": digest(BENCH / "rate174/experiment.py"),
        "bf16_job": REFERENCE,
        "bf16_observed_shard_hashes": sha,
        "runs": {},
    }
    pairs = {
        k: {"id": k[1], "task": r["task"], "n": r["n"], "bf16": r["base"]}
        for k, r in ref.items()
    }
    for name, job in JOBS.items():
        info = ledger(name, manifest_hash)
        history["runs"][name] = info
        results = BENCH / name / "results"
        summary = read(results / (f"{job}.json" if name == B else f"long-{job}.json"))
        check(summary["job"] == job and summary["hashes"] == info["hashes"], name)
        run, _ = load_run(root, manifest, job, info["hashes"], info["shards"])
        check_totals(run, summary)
        for k, r in run.items():
            check(r["reference_job"] == REFERENCE and r["base"] == ref[k]["base"], k)
            check(r["control"] == ref[k]["versions"]["test"]["score"], k)
            pairs[k][name] = r["versions"]["test"]["score"]
    return pairs, history


def percent(x, y):
    return 100 * x / y if y else None


def mcnemar(wins, losses):
    """Exact two-sided binomial test conditional on binary discordant pairs."""
    n = wins + losses
    if not n:
        return None
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (1 << n))


def versus_bf16(base, pred):
    den, score = math.fsum(base), math.fsum(pred)
    change = [p - b for p, b in zip(pred, base, strict=True)]
    lost = math.fsum(-d for d in change if d < 0)
    gained = math.fsum(d for d in change if d > 0)
    perfect = base.count(1)
    retained = sum(b == p == 1 for b, p in zip(base, pred, strict=True))
    return {
        "bf16": den, "score": score, "performance": percent(score, den),
        "losses": sum(d < 0 for d in change), "gains": sum(d > 0 for d in change),
        "lost_score": lost, "gained_score": gained,
        "retained_score": den - lost, "score_retention": percent(den - lost, den),
        "bf16_correct": perfect, "correct": pred.count(1),
        "retained": retained, "retention": percent(retained, perfect),
    }


def paired(base, b, c, metric):
    diff = [x - y for x, y in zip(b, c, strict=True)]
    wins = sum(d > 0 for d in diff)
    losses = sum(d < 0 for d in diff)
    delta = math.fsum(diff)
    out = {
        "wins": wins, "losses": losses, "ties": len(diff) - wins - losses,
        "delta_score": delta, "delta_pp": percent(delta, math.fsum(base)),
    }
    if metric in ("contains", "exact"):
        out["mcnemar_exact_p"] = mcnemar(wins, losses)
        out["wins_when_bf16_correct"] = sum(d > 0 and a == 1 for d, a in zip(diff, base))
        out["losses_when_bf16_correct"] = sum(d < 0 and a == 1 for d, a in zip(diff, base))
    return out


def summarize(rows):
    out = {"n": len(rows), **{name: {} for name in JOBS}, "B_minus_C": {}}
    for metric in METRICS:
        base = [r["bf16"][metric] for r in rows]
        values = {name: [r[name][metric] for r in rows] for name in JOBS}
        for name, pred in values.items():
            out[name][metric] = versus_bf16(base, pred)
        out["B_minus_C"][metric] = paired(base, values[B], values[C], metric)
    return out


def focus(rows):
    """Separate changes to the 2Wiki comparison from all other contributions."""
    wiki = [r for r in rows if r["task"] == "2wikimqa"]
    rest = [r for r in rows if r["task"] != "2wikimqa"]
    details = {}
    for metric in METRICS:
        b = [r[B][metric] for r in wiki]
        c = [r[C][metric] for r in wiki]
        baseline = [r["bf16"][metric] for r in wiki]
        pairs = paired(baseline, b, c, metric)
        den = math.fsum(r["bf16"][metric] for r in rows)
        outside = math.fsum(r[B][metric] - r[C][metric] for r in rest)
        total = math.fsum(r[B][metric] - r[C][metric] for r in rows)
        check(abs(pairs["delta_score"] + outside - total) < 1e-8, metric)
        details[metric] = {
            "B_minus_C": pairs,
            "wiki_contribution_pp": percent(pairs["delta_score"], den),
            "other_tasks_contribution_pp": percent(outside, den),
            "total_delta_pp": percent(total, den),
            "explanation": (
                f"Among {len(wiki)} 2wikimqa pairs, B scored higher on {pairs['wins']} "
                f"and lower on {pairs['losses']}. The B minus C gap was "
                f"{pairs['delta_score']:+.6g} points here and {outside:+.6g} elsewhere, "
                f"giving {total:+.6g} points across the full panel."
            ),
        }
    return {
        "metrics": details,
        "discordant_items": [
            r for r in wiki if any(r[B][m] != r[C][m] for m in METRICS)
        ],
        "limits": (
            "The archived rows support comparisons of awarded scores only. "
            "Equal scores can hide different outputs. A substring hit without an "
            "exact hit does not identify the extra words, answer quality or cause. "
            "The panel provides no evidence about individual OJ questions."
        ),
    }


def mode_summary(rows):
    def lengths(group):
        result = {
            label: summarize([r for r in group if lo <= r["n"] < hi])
            for label, (lo, hi) in BINS.items()
        }
        check(sum(v["n"] for v in result.values()) == len(group), "length bins")
        return result

    def tasks(keys):
        return [r for r in rows if r["task"] in keys]

    other = [r for r in rows if r["task"] not in PANELS["retrieval"]]
    ood = {
        name: summarize(tasks(PANELS[name]))
        for name in ("summary", "code", "classification")
    }
    return {
        "all": summarize(rows),
        "no_retrieval": summarize(other),
        "qa": summarize(tasks(PANELS["qa"])),
        "qa_plus_retrieval": summarize(tasks(PANELS["qa"] + PANELS["retrieval"])),
        "retrieval": summarize(tasks(PANELS["retrieval"])),
        "ood": {"all": summarize(tasks(sum((PANELS[k] for k in ood), ()))), **ood},
        "by_task": {k: summarize(tasks([k])) for k in sorted({r["task"] for r in rows})},
        "by_length": lengths(rows),
        "by_length_no_retrieval": lengths(other),
        "2wikimqa_diagnostic": focus(rows),
    }


def main():
    pairs, history = load_history(Path(os.environ["KV_WORK"]) / "rate174")
    report = {
        "sources": history,
        "protocol": {
            "historical": "Repeated-use LongBench v1 validation, 640 paired IDs per mode.",
            "aliases": {"B": B, "C": C, "baseline": MAIN},
            "panels": PANELS,
            "ood": "Separate summary, code and classification panel, also in all and no_retrieval.",
            "length_tokens_half_open": BINS,
            "length": "Actual compressed token count, prefix for delayed and full input for prompt.",
            "lb": "Archived task-specific metric. Partial credit is possible.",
            "strings": "Old scores use casefold and collapsed whitespace, with nonempty references.",
            "performance": "100 times sum of scores divided by the same mode's BF16 sum.",
            "retention": "Percent of perfect BF16 items still perfect after compression.",
            "score_retention": "100 times sum of pairwise minima divided by the BF16 sum.",
            "B_minus_C": "Positive differences and wins favor B. Comparisons use matching IDs.",
            "mcnemar": "Two-sided exact unadjusted descriptive p for binary scores. Null for no discordance.",
            "null_denominators": "A zero denominator yields null.",
        },
        "modes": {},
    }
    for mode in MODES:
        results = mode_summary([r for (m, _), r in pairs.items() if m == mode])
        report["modes"][mode] = results
        print(mode, json.dumps(results["all"]["B_minus_C"]))
        for detail in results["2wikimqa_diagnostic"]["metrics"].values():
            print(detail["explanation"])
    dest = HERE / "results/regression.json"
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(dest)
    print(dest)


if __name__ == "__main__":
    main()
