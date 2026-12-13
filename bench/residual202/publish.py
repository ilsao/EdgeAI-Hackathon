"""Choose a speed setting from matched development scores and long stress tests."""

import json

from make import HERE, SUB, digest


def get(p):
    return json.loads((HERE / p).read_bytes())


def select():
    dev = get("../timing/results/aware.json")
    stress = get("../timing/results/stress.json")
    assert dev["n"] == 240 and stress["n"] == 16
    cand = get("selection.json")
    assert cand["pick"] is not None
    t = stress["arms"]
    data = dev["arms"]
    ok = [
        k
        for k in ("batch", "cap48")
        if not t[k]["late"]
        and not data[k]["late"]
        and data[k]["score"] >= data["reference"]["score"] - 1e-9
    ]
    selected = max(
        ok,
        key=lambda k: (data[k]["score"], data[k]["unchanged"], -t[k]["total"][2]),
        default="reference",
    )
    asset = SUB / "refine198/assets.pt"
    result = {
        "delayed": cand["pick"],
        "direct": selected,
        "assets": digest(asset),
        "floor": 175,
        "traces": [
            "results/blocks.json",
            "results/novels.json",
            "results/projection.json",
        ],
        "policy": "Use the eligible residual arm, and the highest-scoring accelerated development option without a regression, breaking ties by output agreement and then stress duration.",
    }
    print(result)
    (HERE / "release.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    select()
