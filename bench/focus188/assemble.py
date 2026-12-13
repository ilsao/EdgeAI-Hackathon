"""Select the direct horizon once and compile the final submission."""

import json
import os
import subprocess

from extended import extended
from make import HERE, SUB, build, digest


def get(key):
    return json.loads((HERE / "results" / (key + ".json")).read_bytes())


def main():
    cfg = json.loads((HERE / "selection.json").read_bytes())
    assert not cfg["more"]
    scores = {}
    for k in ("refine", "extended"):
        dev = get(k)
        task = get(k + "-risk")["data"][k]
        assert dev["n"] == 240
        if (
            dev["ratio"] >= 185
            and task["below95"] <= 0.01
            and task["performance"] >= 99
        ):
            scores[k] = task["performance"] - 100 * task["below95"] - 4 * task["rms"]
    horizon = max(scores, key=scores.get)
    cfg.update(direct=horizon, direct_scores=scores, dev_direct=get(horizon)["jobs"])
    print(cfg)
    name = "focus188"
    assert not (HERE / "locked.json").exists()
    lock = json.loads((HERE / "focus188.json").read_bytes())
    dest = SUB / name
    assert all(digest(dest / k) == v for k, v in lock.items())
    (HERE / "results" / "extended-hash.json").write_text(
        json.dumps(lock, indent=2) + "\n"
    )
    source = build()
    if horizon == "extended":
        source = extended(source)
    delayed = cfg["delayed"]
    assert delayed in ("weak", "wide", "lean")
    if delayed != "weak":
        source = source.replace(
            "return apply(layers,packet[1],0.4)", "return apply(layers,packet[1],1.0)"
        )
    if delayed == "lean":
        source = source.replace(
            "lowrank(cov,room,2.)", "lowrank(cov,min(41500,room),2.)"
        )
    path = dest / "compress.py"
    path.write_text(source)
    ruff = os.environ["KV_WORK"] + "/uv-cache/archive-v0/lmR6oL3KjgmbwysZ/bin/ruff"
    subprocess.run([ruff, "format", str(path)], check=True)
    subprocess.run([ruff, "check", str(path)], check=True)
    lock["compress.py"] = digest(path)
    (HERE / "focus188.json").write_text(json.dumps(lock, indent=2) + "\n")
    (HERE / "selection.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(lock)


if __name__ == "__main__":
    main()
