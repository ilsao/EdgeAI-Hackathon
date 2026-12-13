"""Summarize real archive sizes and development decisions before generating a new codec."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def get(name):
    return json.loads((HERE / "results" / (name + ".json")).read_bytes())


def main():
    base = get("detail")["arms"]["equal"]
    acceptable = []
    for trial in ("detail", "lattice", "cloze"):
        d = get(trial)
        assert d["arms"]["equal"] == base
        for key, v in d["arms"].items():
            if key in ("wide", "equal"):
                continue
            if (
                v["correct"] >= base["correct"]
                and v["score"][0] >= base["score"][0]
                and v["cost"] <= base["cost"]
            ):
                acceptable.append(key)
    assert not acceptable
    test = get("boundary")["cases"]
    masks = get("binary")["cases"]
    assert len(test) == len(masks) == 12
    assert all(
        a["tag"] == b["tag"] and a["n"] == b["n"]
        for a, b in zip(test, masks, strict=True)
    )
    rescue = json.loads((HERE.parent / "factor193/results/rescue.json").read_text())
    assert (
        rescue["n"] == 240
        and rescue["rescue"]["perf"] > rescue["cascade"]["perf"]
        and rescue["equal"] > 0.6875
    )
    choice = get("choice")
    assert choice["n"] == 1200
    selected = {
        "delayed": "equal",
        "direct": "rescue",
        "boundary": sum(a["saved"] for a in test) > 0,
        "mask_order": 1,
        "cases": len(test),
        "byte_delta": {
            "edge": sum(max(0, a["saved"]) for a in test),
            "bitmap": sum(max(0, a["old"] - a["1"][0]) for a in masks),
        },
        "positive": {
            "edge": sum(a["saved"] > 0 for a in test),
            "bitmap": sum(a["old"] > a["1"][0] for a in masks),
        },
    }
    assert selected["positive"]["bitmap"] > 0
    with (HERE / "selection.json").open("x") as out:
        out.write(json.dumps(selected, indent=2) + "\n")
    print(selected)


if __name__ == "__main__":
    main()
