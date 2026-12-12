"""Choose the better of two preselected candidates using only single-sample dev results."""

import json
from pathlib import Path

from package import run

here = Path(__file__).resolve().parent
d = json.loads((here / "results/compare-1019314.json").read_text())
assert (
    d["mode"] == "single" and d["n"] == 240 and d["single_control_changed_scores"] == 0
)
assert set(d["performance"]) == {"p1", "p1.7", "a1.6"}
winner = max(("p1.7", "a1.6"), key=d["performance"].get)
print("single dev candidate", winner, d["performance"][winner])
run(winner)
(here / "results/choice.json").write_text(
    json.dumps(
        {
            "source_job": d["job"],
            "choice": winner,
            "selected_performance": d["performance"][winner],
            "control": d["performance"]["p1"],
        },
        indent=2,
    )
    + "\n"
)
