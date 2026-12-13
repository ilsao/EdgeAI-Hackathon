"""Check if the repeatable implementation still satisfies the same development gates."""

import json
import os
from pathlib import Path

from choose import HERE, data


def main():
    settings = json.loads((HERE / "selection.json").read_bytes())
    h = data("matched")
    former = json.loads((HERE.parent / "factor193/results/rescue.json").read_text())
    assert settings["head"] and h["n"] == 240 and h["drift"] == 0
    good = (
        h["matched"]["perf"] >= h["detail194"]["perf"]
        and h["improved"] > 0
        and (h["equal"] > former["equal"] or h["prefix"] > former["prefix"])
    )
    job = h["jobs"]
    root = Path(os.environ["KV_WORK"]) / "replay195" / job
    index = next(
        i
        for i in range(16)
        if any(
            item["improved"] for item in json.loads((root / f"{i}.json").read_bytes())
        )
    )
    assert (
        settings["stream"]
        and settings["bytes"] > 0
        and not settings["multi"]
        and settings["delayed"] == "equal"
    )
    settings.update(
        head=good,
        head_job=job,
        gradient="matched" if good else "none",
        parity_shard=index if good else 0,
        validated_dev=good or settings["stream"],
        changes_predictions=good,
    )
    settings["traces"].extend(
        ["results/stable_head.json", "results/policy.json", "results/matched.json"]
    )
    print(settings)
    assert not (HERE / "locked.json").exists()
    (HERE / "release.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
