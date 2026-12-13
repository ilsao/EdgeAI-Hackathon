"""Prespecified paired comparisons of OJ proxy scores. No predictions are retained."""

from collections import defaultdict

import numpy as np

if __package__:
    from .metrics import METRICS, aggregate
else:
    from metrics import METRICS, aggregate

SEED = 192176
REPS = 5000
BINS = ("4-8k", "8-12k", "12-16k")
TARGET = dict(
    single=20, multi=20, extract=15, mc=15, integrate=10, trace=10, retrieve=10
)
QA = dict(single=40, multi=40, integrate=20)
A, B, C = "final", "fit176", "sentry192"
PAIRS = ((B, C), (C, A), ("jointkv", "spectrum197"))


def _weights(counts):
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items() if v}


def _bootstrap(data, groups):
    """Return task means. Row zero uses observed data. Other rows resample IDs."""
    rng = np.random.default_rng(SEED)
    cells = defaultdict(list)
    for i, (kind, length) in enumerate(groups):
        cells[kind, length].append(i)
    totals = {}
    for (kind, length), indices in sorted(cells.items()):
        x = data[indices]
        n = len(x)
        if kind not in totals:
            totals[kind] = np.zeros((REPS + 1, *data.shape[1:]))
        draws = rng.multinomial(n, np.full(n, 1.0 / n), size=REPS)
        totals[kind][0] += x.sum(0)
        # All versions, metrics and modes of each question share a single draw.
        totals[kind][1:] += (draws @ x.reshape(n, -1)).reshape(REPS, *data.shape[1:])
    return {k: x / sum(g[0] == k for g in groups) for k, x in totals.items()}


def _comparison(means, names):
    """Ratio of weighted mean scores. Ties never satisfy a strict order."""
    den = means[:, 0]
    versions = {name: means[:, i] for i, name in enumerate(names, 1)}
    valid = den[1:] > 0
    out = {
        "bf16_mean": float(den[0]),
        "performance": {
            name: float(100 * v[0] / den[0]) if den[0] else None
            for name, v in versions.items()
        },
        "valid_draws": int(valid.sum()),
        "comparisons": {},
    }
    if not den[0]:
        out["ranking"] = None
        if {A, B, C} <= versions.keys():
            out["b_gt_c_gt_a"] = out["bootstrap_b_gt_c_gt_a"] = None
        return out
    out["performance_ci95"] = {
        name: np.percentile(100 * v[1:][valid] / den[1:][valid], [2.5, 97.5]).tolist()
        if valid.any()
        else None
        for name, v in versions.items()
    }
    ranks = []
    for name in sorted(versions, key=lambda n: -versions[n][0]):
        if not ranks or versions[ranks[-1][0]][0] - versions[name][0] > 1e-12:
            ranks.append([])
        ranks[-1].append(name)
    out["ranking"] = ranks
    for left, right in PAIRS:
        if left not in versions or right not in versions:
            continue
        delta = versions[left] - versions[right]
        pp = 100 * delta[1:][valid] / den[1:][valid]
        out["comparisons"][left + "_minus_" + right] = {
            "estimate_pp": float(100 * delta[0] / den[0]),
            "ci95_pp": np.percentile(pp, [2.5, 97.5]).tolist() if len(pp) else None,
        }
    if {A, B, C} <= versions.keys():
        order = (versions[B] > versions[C] + 1e-12) & (
            versions[C] > versions[A] + 1e-12
        )
        out["b_gt_c_gt_a"] = bool(order[0])
        out["bootstrap_b_gt_c_gt_a"] = (
            float(order[1:][valid].mean()) if valid.any() else None
        )
    return out


def _distributions(data, groups, names):
    means = _bootstrap(data, groups)
    scenarios = {
        "observed": {k: sum(g[0] == k for g in groups) for k in means},
        "target": TARGET,
        "no_retrieval": {k: w for k, w in TARGET.items() if k != "retrieve"},
        "qa_heavy": QA,
    }
    output = {}
    for label, counts in scenarios.items():
        missing = sorted(counts.keys() - means.keys())
        weights = _weights(counts)
        result = output[label] = {"weights": weights, "metrics": {}}
        if missing:
            result["missing_tasks"] = missing
            continue
        overall = sum(w * means[k] for k, w in weights.items())
        result["metrics"] = {
            m: _comparison(overall[:, i], names) for i, m in enumerate(METRICS)
        }
    return output


def _controlled_length(data, groups, names):
    """Direct standardization of exact scores on common task support only."""
    cells = defaultdict(list)
    for scores, (kind, length) in zip(data, groups, strict=True):
        cells[length, kind].append(scores[METRICS.index("exact")])
    sizes = {
        b: {k: len(cells[b, k]) for k in TARGET}
        for b in BINS
        if any(g[1] == b for g in groups)
    }
    weights = _weights(
        {k: w for k, w in TARGET.items() if all(s[k] for s in sizes.values())}
    )
    out = {"sizes": sizes, "weights": weights, "exact": {}}
    if len(sizes) < 2 or not weights:
        return out
    for b in sizes:
        scores = sum(w * np.mean(cells[b, k], axis=0) for k, w in weights.items())
        out["exact"][b] = {
            "bf16_mean": float(scores[0]),
            "performance": {
                name: float(100 * scores[i] / scores[0]) if scores[0] else None
                for i, name in enumerate(names, 1)
            },
        }
    return out


def _paired_counts(rows, names):
    """Raw directional changes over all evaluated answers, including both modes."""
    output = {}
    for left, right in PAIRS:
        if left not in names or right not in names:
            continue
        metrics = output[left + "_minus_" + right] = {}
        for metric in METRICS:
            change = [
                r["versions"][left][metric] - r["versions"][right][metric] for r in rows
            ]
            metrics[metric] = {
                "gains": sum(d > 0 for d in change),
                "losses": sum(d < 0 for d in change),
                "ties": sum(d == 0 for d in change),
            }
    return output


def _mode(units):
    """One unit contains one answer per mode for the same (kind, id)."""
    # The delayed length anchors both members when a suffix crosses a bin edge.
    rows = [dict(row, bin=unit[0]["bin"]) for unit in units for row in unit]
    versions = [set(r["versions"]) for r in rows]
    names = sorted(set.intersection(*versions))
    if not names:
        raise ValueError("No version has complete paired observations")
    rows = [dict(r, versions={n: r["versions"][n] for n in names}) for r in rows]
    overall = aggregate(rows)
    # [questions, modes, metrics, BF16 + versions]. Average raw scores before
    # taking ratios, preserving the covariance between the two mode outcomes.
    matrix = np.array(
        [
            [[r["bf16"][m], *(r["versions"][n][m] for n in names)] for m in METRICS]
            for r in rows
        ],
        dtype=float,
    )
    data = matrix.reshape(len(units), -1, len(METRICS), len(names) + 1).mean(1)
    groups = [(u[0]["kind"], u[0]["bin"]) for u in units]

    def breakdown(field, values):
        by = defaultdict(list)
        for row in rows:
            by[row[field]].append(row)
        return {v: aggregate(by[v]) for v in values if v in by}

    return {
        "n": len(units),
        "answers": len(rows),
        "versions": names,
        "excluded_incomplete_versions": sorted(set.union(*versions) - set(names)),
        "overall": overall,
        "by_task": breakdown("kind", TARGET),
        "by_length": breakdown("bin", BINS),
        "paired_counts": _paired_counts(rows, names),
        "distributions": _distributions(data, groups, names),
        "length_controlled": _controlled_length(data, groups, names),
    }


def analyze(rows):
    """Produce JSON-ready comparisons. The mixed result uses matched IDs only."""
    index = defaultdict(dict)
    for r in rows:
        if r["kind"] == "join":
            r = dict(r, kind="integrate")
        mode, key = r["mode"], (r["kind"], r["id"])
        if (
            mode not in ("delayed", "prompt")
            or r["kind"] not in TARGET
            or r["bin"] not in BINS
        ):
            raise ValueError("Unrecognized mode, question type or length class")
        if key in index[mode]:
            raise ValueError("Duplicate question in a mode")
        index[mode][key] = r

    modes = {}
    for mode, items in sorted(index.items()):
        modes[mode] = _mode([(items[k],) for k in sorted(items, key=str)])
    if len(index) == 2:
        d, p = index["delayed"], index["prompt"]
        keys = sorted(d.keys() & p.keys(), key=str)
        if keys:
            units = [(d[k], p[k]) for k in keys]
            modes["mixed"] = _mode(units)
            modes["mixed"]["length_bin_changes"] = sum(
                a["bin"] != b["bin"] for a, b in units
            )
    return {
        "protocol": {
            "primary": "exact",
            "aliases": {"A": A, "B": B, "C": C},
            "bootstrap": {
                "seed": SEED,
                "replicates": REPS,
                "strata": ["kind", "bin"],
                "unit": ["kind", "id"],
                "ci": "paired percentile 95%",
            },
            "mixed": "50/50 paired raw scores, stratified by delayed length. Counts include both answers.",
            "length_controlled": "Target weights renormalized to tasks observed in every available bin.",
        },
        "modes": modes,
    }
