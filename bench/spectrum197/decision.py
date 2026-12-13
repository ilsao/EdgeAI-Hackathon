"""Select only lossless recodings that reduce the total size."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(k):
    return json.loads((HERE / "results" / f"{k}.json").read_bytes())["cases"]


def main():
    assert not (HERE / "locked.json").exists()
    cfg = json.loads((HERE / "release.json").read_bytes())
    previous = read("multi")
    new = read("latent")
    assert len(previous) == len(new) == 12
    for a, b in zip(previous, new, strict=True):
        assert all(a[k] == b[k] for k in ("before", "tag", "n"))
    delta = [a["after"] - b["after"] for a, b in zip(previous, new, strict=True)]
    use = min(delta) >= 0 and sum(delta) > 0
    result = {
        "differential": use,
        "saved": sum(delta),
        "changed": sum(b["differential"] for b in new),
        "direct": cfg["direct"],
        "delayed": cfg["delayed"],
        "stream": cfg["stream"],
    }
    print(result)
    (HERE / "decision.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
