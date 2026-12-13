"""Only fixed development scores enter this choice."""

import json

from packaging185 import HERE, sha


def read(name):
    return json.loads((HERE / "results" / (name + ".json")).read_bytes())


def choose():
    delay = read("actual-risk")["data"]
    split = read("split")
    race = split["race"]
    kl = split["delayed"]
    prior = json.loads((HERE.parent / "lift185/results/1024571-full.json").read_bytes())
    race["peak"] = prior["race"]["peak"]
    kl["peak"] = prior["delayed"]["peak"]
    options = {}
    for k in delay:
        if k in ("lift185", "fit176", "broad"):
            continue
        if (
            race[k]["correct"] < race["fit176"]["correct"]
            or kl[k]["metrics"][0] > 1.05 * kl["lift185"]["metrics"][0]
        ):
            continue
        if delay[k]["performance"] < delay["fit176"]["performance"]:
            continue
        passed = (
            race[k]["correct"] >= race["lift185"]["correct"]
            and delay[k]["performance"] >= delay["lift185"]["performance"]
        )
        options[k] = [
            int(passed),
            (race[k]["correct"] * 100 / 987 + delay[k]["performance"] + delay[k]["p10"])
            / 3,
        ]
    prompt = {}
    for k in ("prefix", "short"):
        raw = read(k)
        stats = read(k + "-risk")["data"]
        if (
            raw["first"] < 239 / 240
            or stats[k]["performance"] < stats["fit176"]["performance"]
        ):
            continue
        prompt[k] = [-stats[k]["below95"], stats[k]["p10"], raw["equal"]]
    assert prompt and options
    pick = {
        "direct": max(prompt, key=prompt.get),
        "delayed": max(options, key=options.get),
        "prompt_order": prompt,
        "delayed_order": options,
    }
    pick["digests"] = {
        k: sha(HERE / "results" / (k + ".json"))
        for k in [
            "split",
            "actual-risk",
            "prefix",
            "prefix-risk",
            "short",
            "short-risk",
            "dev-shards",
        ]
    }
    return pick


if __name__ == "__main__":
    choice = choose()
    with (HERE / "selection.json").open("x") as f:
        f.write(json.dumps(choice, indent=2) + "\n")
    print(choice)
