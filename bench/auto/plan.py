"""Create a signed development-only manifest. No validation data used in ranking."""

import random

import pyarrow.parquet as pq
import torch
from base_store import path as cachefile
from base_store import version
from formats import score_path
from mc import DATA
from narrative import DIGEST, FILE, HERE, examples
from poolio import POOL, REPO, WORK, freeze, read, sha, write
from reading import PLANSHA
from splits import digest, f, manifest


def init():
    import re

    from poolio import make_dirs

    make_dirs()
    assert sha(FILE) == DIGEST and sha(HERE / "training.json") == PLANSHA
    assert not any(read(HERE / "results/overlap.json").values())
    tok = f.tokenizer()
    fixed = manifest("dev")
    f.batch = lambda: fixed
    f.prepare()
    prefixes = torch.load(f.tmp / "prefixes", weights_only=True)
    labels = f.source(fixed, ("answers", "all_classes"))
    meta = {}
    refs = {}
    for sh in range(16):
        historical = read(WORK / "refine198" / "1026904" / f"{sh}.json")
        previous = read(WORK / "guard191" / "1025771" / f"{sh}.json")
        logs = (
            REPO / f"logs/slurm/slurm-1027631-012-blocks202-rank{sh}.out"
        ).read_text()
        costs = {
            (tag, int(ix)): float(t)
            for tag, ix, t in re.findall(
                r"^(race|delayed) (\d+) \d+ ([\d.]+)$", logs, re.MULTILINE
            )
        }
        for x, y in zip(historical, previous, strict=True):
            assert all(x[k] == y[k] for k in ("tag", "ix", "n"))
            tag, ix = x["tag"], x["ix"]
            if tag == "race":
                key = f"r{ix}"
                control = sum(v[2] for v in x["metrics"]["consistent"])
                bf = None
            else:
                key = x["id"]
                assert y["id"] == key
                control = x["metrics"]["consistent"][0]
                bf = y["metrics"]["bf16"][0]
            refs[key] = (control, bf, costs[tag, ix])

    def add(key, ids, query, grade, cost):
        p = POOL / "data" / (key + ".pt")
        torch.save((ids, query, grade), p)
        base = cachefile("1027631-203", "novels" if key[0] == "q" else "blocks", ids)
        meta[key] = {"n": ids.numel(), "sha": sha(p), "base": sha(base), "cost": cost}

    for ix, (r, ids) in enumerate(zip(fixed, prefixes, strict=True)):
        s, limit = torch.load(f.tmp / f"suffix{ix}", weights_only=True)
        assert (
            digest(ids.tolist()) == r["prefix_hash"]
            and digest(s.tolist()) == r["suffix_hash"]
            and r["limit"] == limit
        )
        a = labels[r["id"]]
        control, bf, cost = refs[r["id"]]
        spec = {**r, "answers": a["answers"], "classes": a["all_classes"]}
        add(f"l{ix}", ids, (s, limit), (spec, control, bf), cost)
    for ix in range(240):
        key = f"r{ix}"
        control, bf, cost = refs[key]
        ids = torch.load(DATA / f"prefix{ix}.pt", weights_only=True)
        add(key, ids, ix, (None, control, bf), cost)
    gold = pq.read_table(FILE, columns=["gold_label"])["gold_label"]
    specs = {r["body"]: r["queries"] for r in read(HERE / "training.json")["rows"]}
    for sh in range(16):
        f.shard = sh
        old = read(score_path("1027504", sh))
        for ix, (doc, p, suffixes) in enumerate(examples(tok)):
            assert old[ix]["doc"] == doc
            targets = [
                order.index(int(gold[i].as_py()) - 1)
                for i, order, style, n in specs[doc]
            ]

            def correct(k, ix=ix, old=old, targets=targets):
                return [
                    sum(
                        z[j] == v
                        for z, v in zip(old[ix]["arms"][k], targets, strict=True)
                    )
                    for j in range(3)
                ]

            add(
                f"q{sh * 7 + ix}",
                torch.tensor(p),
                [s for _, _, s in suffixes],
                (targets, correct("consistent"), correct("bf16")),
                10.0,
            )
    assert len(meta) == 592
    rng = random.Random(772314)
    order = []
    keys = {c: sorted(k for k in meta if k.startswith(c)) for c in "lrq"}
    for v in keys.values():
        rng.shuffle(v)
    for sizes in ((2, 2, 2), (18, 18, 12), (76, 76, 40), (240, 240, 112)):
        stage = []
        for c, n in zip("lrq", sizes, strict=True):
            stage.extend(k for k in keys[c][:n] if k not in order)
        rng.shuffle(stage)
        order += stage
    assert len(set(order)) == len(order) == 592
    plan = {"meta": meta, "order": order, "version": version()}
    write(POOL / "plan.json", dict(**plan, sha=freeze(plan)))
    print("dev plan", len(meta), freeze(plan), flush=True)


if __name__ == "__main__":
    init()
