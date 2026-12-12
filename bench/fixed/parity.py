"""Audit the packaged decoder against single-example dev results, reporting counts only."""

import hashlib
import json
import sys

from summary import check, here, main, rows


def run():
    split, job, name = sys.argv[1:4]
    assert (split, name) == ("dev", "refined")
    lock = json.loads((here.parent / name / "freeze.json").read_text())
    for k, v in lock.items():
        path = here.parents[1] / "highrate" / "submissions" / name / k
        assert hashlib.sha256(path.read_bytes()).hexdigest() == v
    main()
    result = json.loads((here / "results" / f"dev-{job}.json").read_text())
    choice = json.loads((here / "results/choice.json").read_text())
    trial = rows(choice["source_job"])
    check(trial, split)
    reference = {r["id"]: r for r in trial}
    actual = rows(job)
    result.update(
        compare_job=choice["source_job"],
        choice=choice["choice"],
        hash=lock,
        size_mismatches=sum(r["size"] != reference[r["id"]]["size"] for r in actual),
        score_mismatches=sum(
            r["pred"] != reference[r["id"]]["pred"][choice["choice"]] for r in actual
        ),
    )
    print(json.dumps(result, indent=2))
    (here / "results/parity.json").write_text(json.dumps(result, indent=2) + "\n")
    assert (
        result["size_mismatches"]
        == result["score_mismatches"]
        == result["baseline_mismatches"]
        == 0
    )


if __name__ == "__main__":
    run()
