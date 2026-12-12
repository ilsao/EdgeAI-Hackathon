"""Select a frozen correction using average teacher-forced divergence on dev."""

import json
import math
import sys

from summary import here, rows


def run(job):
    data = rows(job)
    assert len(data) == 240
    keys = list(data[0])
    assert all(list(r) == keys for r in data)

    def report(key):
        a, b, c, d = [
            sum(values) / len(values)
            for values in zip(*(r[key] for r in data), strict=True)
        ]
        assert all(math.isfinite(v) for v in (a, b, c, d))
        return {
            "kl": a,
            "first4_kl": b,
            "tv": c,
            "agree": d,
            "weighted": 0.65 * a + 0.35 * b,
        }

    results = {k: report(k) for k in keys}
    winner = min(keys, key=lambda k: results[k]["weighted"])
    info = {
        "job": job,
        "control": keys[0],
        "n": len(data),
        "choice": winner,
        "values": results,
    }
    print(json.dumps(info, indent=2))
    (here / "results" / f"divergence-{job}.json").write_text(
        json.dumps(info, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(sys.argv[1])
