"""Choose at most one allocation using teacher agreement on the held-out training prefixes."""

import json

import torch
from allocation import variants
from marginal import HERE, folder


def get(key):
    return json.loads((HERE / "results" / (key + ".json")).read_bytes())


def main():
    arms = get("allocation")["arms"]
    base = arms["consistent"]

    def qualify(a):
        return {
            "overall_kl": a["all"]["kl"] < base["all"]["kl"],
            "agreement": a["all"]["match"] >= base["all"]["match"],
            "choices": a["choice"]["match"] >= base["choice"]["match"]
            and a["choice"]["kl"] < base["choice"]["kl"],
            "floor": a["minimum"] >= 185,
            "size": a["ratio"] >= base["ratio"],
        }

    tests = {k: qualify(a) for k, a in arms.items() if k != "consistent"}
    record = json.loads((HERE / "decision.json").read_bytes())
    assert record["checks"] == tests and not record["eligible"]
    best = min(tests, key=lambda k: arms[k]["all"]["kl"])
    assert best == "rms"
    checked = get("compact")
    assert abs(checked["before"] - arms[best]["ratio"]) < 1.0e-8
    assert abs(checked["consistent"] - base["ratio"]) < 1.0e-8
    assert checked["after"] >= base["ratio"] and checked["min_ratio"] >= 185
    assert all(v for k, v in tests[best].items() if k != "size")
    j = get("marginal")["job"]
    maps = torch.load(folder(j) / "offsets.pt", weights_only=True)
    source = json.loads((HERE.parent / "refine198/refine198.json").read_bytes())
    cfg = {
        "direct": "prior",
        "delayed": "consistent",
        "stream": "spectrum197",
        "head": True,
        "assets": source["assets.pt"],
        "allocation_job": j,
        "allocation": best,
        "offset": dict(variants(maps))[best].tolist(),
        "traces": [
            "decision.json",
            "results/compact.json",
            "results/probe.json",
            "results/veto.json",
            "results/marginal.json",
            "results/allocation.json",
        ],
    }
    with (HERE / "release.json").open("x") as f:
        f.write(json.dumps(cfg, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
