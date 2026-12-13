"""Check if the repeatable implementation still satisfies the same development gates."""

import json
import os
from pathlib import Path

from choose import HERE, data


def main():
    settings = json.loads((HERE / "selection.json").read_bytes())
    h = data("stable_head")
    former = json.loads((HERE.parent / "factor193/results/rescue.json").read_text())
    assert settings["head"] and h["n"] == 240 and h["drift"] == 0
    good = (
        h["stable_head"]["perf"] >= h["detail194"]["perf"]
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
    settings.update(
        head=good, head_job=job, math_sdpa=True, parity_shard=index, validated_dev=good
    )
    settings["traces"].append("results/stable_head.json")
    print(settings)
    if good:
        assert not (HERE / "locked.json").exists()
        (HERE / "release.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
