"""Freeze the follow-up choice before testing the release."""

import json

from choose import HERE, read


def main():
    initial = json.loads((HERE / "release.json").read_bytes())
    rows = read("credit")["arms"]
    b = rows["equal"]
    passed = []
    for k in ("local", "peak", "mix"):
        r = rows[k]
        if (
            r["correct"] >= b["correct"]
            and r["perf"][0] >= b["perf"][0]
            and r["cost"] <= b["cost"]
            and r["ratio"] >= 185.1
            and (
                r["correct"] > b["correct"]
                or r["perf"][0] > b["perf"][0]
                or r["cost"] < b["cost"]
            )
        ):
            passed.append(k)
    chosen = min(passed, key=lambda k: rows[k]["cost"]) if passed else None
    decision = {
        "stream": initial["stream"],
        "direct": initial["direct"],
        "delayed": initial["delayed"],
        "credit": chosen,
    }
    assert not (HERE / "locked.json").exists()
    (HERE / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(decision)
    if chosen is not None:
        raise SystemExit(
            "Rebuild the codec with the passing sign correction before verification."
        )


if __name__ == "__main__":
    main()
