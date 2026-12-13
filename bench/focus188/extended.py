"""Evaluate a longer horizon without increasing the total replay budget beyond pool185."""

import json

from make import HERE, SUB, build, digest


def extended(s):
    return (
        s.replace("range(64 if extend", "range(96 if extend")
        .replace("max(12,6*tokens[0].shape[1])", "max(20,8*tokens[0].shape[1])")
        .replace("1910 if direct", "1900 if direct")
        .replace("budget = 112", "budget = 128")
    )


def save():
    lock = json.loads((HERE / "focus188.json").read_bytes())
    assert all(digest(SUB / "focus188" / k) == v for k, v in lock.items())
    (HERE / "results" / "refine-hash.json").write_text(
        json.dumps(lock, indent=2) + "\n"
    )
    assert not (HERE / "locked.json").exists()
    (SUB / "focus188" / "compress.py").write_text(extended(build()))


if __name__ == "__main__":
    save()
