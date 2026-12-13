"""Require both no loss in development score and no higher root mean squared error."""

import json
import os
from pathlib import Path

from choose import HERE, data


def main():
    settings = json.loads((HERE / "selection.json").read_bytes())
    head = data("stable_head")
    result = data("policy")
    arms = result["arms"]
    assert abs(head["detail194"]["perf"] - arms["before"]["perf"]) < 1.0e-8
    assert abs(head["stable_head"]["perf"] - arms["improved"]["perf"]) < 1.0e-8
    accepted = [
        k
        for k in ("full", "kl", "peak", "full+kl", "kl+peak")
        if arms[k]["adopt"]
        and arms[k]["perf"] >= arms["before"]["perf"]
        and arms[k]["rms"] <= arms["before"]["rms"]
    ]
    print("eligible", accepted)
    if not accepted:
        return
    policy = accepted[0]
    root = Path(os.environ["KV_WORK"]) / "replay195" / result["job"]
    index, ix = next(
        (i, j)
        for i in range(16)
        for j, r in enumerate(json.loads((root / f"{i}.json").read_bytes()))
        if all(r[key] for key in policy.split("+"))
    )
    settings.update(
        head=True,
        head_job=head["jobs"],
        math_sdpa=True,
        policy=policy,
        parity_shard=index,
        parity_case=ix,
        validated_dev=True,
    )
    settings["traces"].extend(["results/stable_head.json", "results/policy.json"])
    assert not (HERE / "locked.json").exists()
    print(settings)
    (HERE / "release.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
