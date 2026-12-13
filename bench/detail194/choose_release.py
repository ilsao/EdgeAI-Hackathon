"""Freeze a conservative candidate from paired greedy development results."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    sel = json.loads((HERE / "selection.json").read_bytes())
    results = json.loads((HERE / "results/contrast.json").read_bytes())
    mc = results["race"]
    lb = results["prompt"]
    assert mc["n"] == 1200 and lb["n"] == 240
    sel["contrast"] = bool(
        mc["better"] > mc["worse"]
        and mc["invalid"][2] <= mc["invalid"][1]
        and lb["scores"][2] >= lb["scores"][1]
        and lb["baseline_drift"] == 0
    )
    sel["run"] = results["job"]
    print(sel)
    with (HERE / "release.json").open("x") as output:
        output.write(json.dumps(sel, indent=2) + "\n")


if __name__ == "__main__":
    main()
