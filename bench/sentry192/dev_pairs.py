"""Descriptive paired development differences with a common resample per prefix."""

import json

import numpy as np
from fd import f
from probe_select import HERE, loc
from transfer_dev import loc as baseline


def main():
    cfg = json.loads((HERE / "selection.json").read_text())
    selected = cfg["delayed"]
    job = cfg["jobs"][int(selected != "equal")]
    anchor = "wide"
    data = [r for i in range(16) for r in json.loads(loc(job, i).read_bytes())]
    ref = [
        r for i in range(16) for r in json.loads(baseline("1025771", i).read_bytes())
    ]
    race, lb = [], []
    for r, y in zip(data, ref, strict=True):
        match = ("tag", "ix", "n") + (("id",) if r["tag"] == "delayed" else ())
        assert all(r[k] == y[k] for k in match)
        new = np.asarray(r["metrics"][selected])
        old = np.asarray(y["metrics"][anchor])
        if r["tag"] == "race":
            diff = (new - old).reshape(-1, 4)[:, 2]
            race.append((diff.sum(), len(diff)))
        else:
            lb.append(np.stack([new - old, y["metrics"]["bf16"]]))
    assert len(race) == len(lb) == 240
    rng = np.random.default_rng(387497)
    n = len(lb)
    draws = rng.integers(0, n, (20000, n))

    def interval(z):
        d, den = z.T
        rep = z[draws].sum(1)
        valid = rep[:, 1] > 0
        a = rep[valid]
        return {
            "delta_pp": 100 * float(d.sum() / den.sum()),
            "better": int((d > 0).sum()),
            "worse": int((d < 0).sum()),
            "interval_pp": np.quantile(
                100 * a[:, 0] / a[:, 1], [0.025, 0.975]
            ).tolist(),
        }

    result = {"job": f.job, "selected": selected, "race": interval(np.array(race))}
    assert np.array(race)[:, 1].sum() == 1200
    for j, k in enumerate(("lb", "contains", "exact")):
        result[k] = interval(np.array(lb)[:, :, j])
    (HERE / "results/dev-paired.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result)


if __name__ == "__main__":
    main()
