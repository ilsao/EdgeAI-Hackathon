"""Descriptive sensitivity tests. These draws are not samples from the OJ."""

import numpy as np
from config import NAMES, OBSERVED
from metrics import METRICS

SEED = 133042
TRIALS = 10000
COUNT = 30


def binary_check():
    # Every equal-weight binary score is a numerator divided by the BF16 hit count.
    # Allow even half-way rounding in either direction.
    result = {}
    for name, (_, _, score) in OBSERVED.items():
        hundredths = round(100 * score)
        possible = [
            (num, den) for den in range(1, COUNT + 1) for num in range(COUNT + 1)
        ]
        closest = min(possible, key=lambda p: abs(100 * p[0] / p[1] - score))
        result[name] = {
            "score": score,
            "closest": list(closest),
            "closest_percent": 100 * closest[0] / closest[1],
            "compatible": any(
                2 * abs(num * 10000 - hundredths * den) <= den for num, den in possible
            ),
        }
    return {
        "items": COUNT,
        "equal_weight_binary": result,
        "minimum_nonzero_shared_gap_pp": 100 / COUNT,
    }


def small_panels(rows):
    """Uniform subsets of the frozen split, no duplicate questions per draw."""
    index = {}
    for row in rows:
        by_mode = index.setdefault(row["id"], {})
        assert row["mode"] not in by_mode
        by_mode[row["mode"]] = row
    keys = sorted(index)
    modes = sorted(index[keys[0]])
    assert all(sorted(g) == modes for g in index.values()) and len(keys) >= COUNT
    rng = np.random.default_rng(SEED)
    sample = np.array(
        [rng.choice(len(keys), COUNT, replace=False) for _ in range(TRIALS)]
    )
    data = np.array(
        [
            [
                [
                    [row["bf16"][m], *(row["versions"][n][m] for n in NAMES)]
                    for m in METRICS
                ]
                for row in (index[key][mode] for mode in modes)
            ]
            for key in keys
        ],
        dtype=float,
    )
    output = {}
    for mode in modes + (["mixed"] if len(modes) == 2 else []):
        # Mixed tests one randomly selected timing per ID, unlike the main paired estimate.
        timing = (
            rng.integers(0, 2, sample.shape) if mode == "mixed" else modes.index(mode)
        )
        totals = data[sample, timing].sum(axis=1)
        stats = output[mode] = {}
        for j, m in enumerate(METRICS):
            x = totals[:, j]
            valid = x[:, 0] > 0
            if not valid.any():
                stats[m] = {"valid": 0}
                continue
            perf = 100 * x[valid, 1:] / x[valid, :1]
            a, b, c = perf.T[:3]
            delta = b - c
            stats[m] = {
                "valid": int(valid.sum()),
                "b_gt_c": float((delta > 1e-9).mean()),
                "b_tie_c": float((np.abs(delta) <= 1e-9).mean()),
                "c_gt_b": float((delta < -1e-9).mean()),
                "b_gt_c_gt_a": float(((delta > 1e-9) & (c > a + 1e-9)).mean()),
                "b_minus_c_pp_percentiles": np.percentile(
                    delta, [2.5, 50, 97.5]
                ).tolist(),
                "at_least_95": {
                    k: float((col >= 95 - 1e-9).mean())
                    for k, col in zip(NAMES, perf.T, strict=True)
                },
            }
    return {"questions": COUNT, "draws": TRIALS, "seed": SEED, "modes": output}


def paired_timing(rows):
    """Interaction of question timing with B vs C, holding the question fixed."""
    index = {}
    for r in rows:
        index.setdefault(r["id"], {})[r["mode"]] = r
    pairs = [index[k] for k in sorted(index) if len(index[k]) == 2]
    if not pairs:
        return {}
    result = {}
    rng = np.random.default_rng(SEED)
    strata = {}
    for i, unit in enumerate(pairs):
        d = unit["delayed"]
        strata.setdefault((d["kind"], d["bin"]), []).append(i)
    x = np.array(
        [
            [
                [
                    [
                        row["bf16"][m],
                        row["versions"]["fit176"][m] - row["versions"]["sentry192"][m],
                    ]
                    for m in METRICS
                ]
                for row in (u["delayed"], u["prompt"])
            ]
            for u in pairs
        ]
    )
    totals = np.zeros((TRIALS, 2, len(METRICS), 2))
    for ids in strata.values():
        n = len(ids)
        count = rng.multinomial(n, np.full(n, 1.0 / n), size=TRIALS)
        totals += (count @ x[ids].reshape(n, -1)).reshape(totals.shape)
    for i, m in enumerate(METRICS):
        point = x[:, :, i].sum(0)
        valid = (totals[:, :, i, 0] > 0).all(1)
        if not point[:, 0].all() or not valid.any():
            result[m] = None
            continue
        effects = 100 * totals[valid, :, i, 1] / totals[valid, :, i, 0]
        delayed, prompt = 100 * point[:, 1] / point[:, 0]
        result[m] = {
            "delayed_minus_prompt_B_minus_C_pp": float(delayed - prompt),
            "ci95_pp": np.percentile(
                effects[:, 0] - effects[:, 1], [2.5, 97.5]
            ).tolist(),
            "valid": int(valid.sum()),
        }
    return result
