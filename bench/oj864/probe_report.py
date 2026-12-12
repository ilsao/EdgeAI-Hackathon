"""Quantify paired effects of moving the suffix across the prefill boundary."""

import json
import os
import sys

import numpy as np
from analysis import HERE, SEED, WORK, digest, family, read, scores


def suffix_info():
    import random

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(WORK / "model", local_files_only=True)
    template = tok.apply_chat_template(
        [{"role": "user", "content": "CONTENT"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    end = template.split("CONTENT")[1]
    ids = tok.encode(end, add_special_tokens=False)
    sampled = random.Random(SEED).sample(
        read(HERE.parent / "fixed/validation.json"), 96
    )
    lengths = [r["length"] - r["cut"] for r in sampled]
    return {
        "template_suffix_length": len(ids),
        "last_four_template_tokens": tok.decode(ids[-4:]),
        "suffix_length_percentiles_min_25_50_75_max": np.percentile(
            lengths, [0, 25, 50, 75, 100]
        ).tolist(),
        "n_gt_four_tokens": sum(n > 4 for n in lengths),
    }


def main():
    paired_job, probe_job = sys.argv[1:]
    result = HERE / "results"
    src = read(result / "diagnostic.json")
    assert src["paired"]["job"] == paired_job
    groups = []
    for i in range(16):
        previous = read(WORK / "oj864" / paired_job / f"{i}.json")
        probe = read(WORK / "oj864" / probe_job / f"{i}.json")
        for a, b in zip(previous, probe, strict=True):
            assert a["id"] == b["id"] and b["source"] == paired_job
            a["probe"] = {
                "pred": b["pred"],
                "base": a["delayed"]["base"],
                "raw": a["prompt"]["raw"],
                "size": a["prompt"]["size"],
            }
            groups.append(a)
    assert len({g["id"] for g in groups}) == len(groups) == 96
    for mode in ("delayed", "prompt"):
        assert scores([a[mode] for a in groups]) == src["paired"][mode]["longbench"]
    out = {
        "job": os.environ["SLURM_ARRAY_JOB_ID"],
        "probe_job": probe_job,
        "paired_job": paired_job,
        "diagnostic_sha256": digest(result / "diagnostic.json"),
        "full_encoding_then_suffix_prefill": scores([a["probe"] for a in groups]),
        "by_family": {
            name: scores([a["probe"] for a in groups if family(a) == name])
            for name in sorted(set(map(family, groups)))
        },
    }
    idx = np.random.default_rng(SEED).integers(96, size=(20000, 96))

    def column(mode, k):
        return np.array([a[mode][k] for a in groups], dtype=float)

    def ratio(mode):
        return (
            100
            * column(mode, "pred")[idx].sum(axis=1)
            / column(mode, "base")[idx].sum(axis=1)
        )

    def contrast(mode):
        diff = column("probe", "pred") - column(mode, "pred")
        return {
            "net_points": float(diff.sum()),
            "better": int((diff > 0).sum()),
            "worse": int((diff < 0).sum()),
            "same": int((diff == 0).sum()),
            "performance_difference_pp_95": np.percentile(
                ratio("probe") - ratio(mode), [2.5, 97.5]
            ).tolist(),
        }

    out["probe_minus_prompt"] = contrast("prompt")
    out["probe_minus_delayed"] = contrast("delayed")
    out["full_prompt_normalized_to_delayed_base"] = float(
        100 * column("prompt", "pred").sum() / column("delayed", "base").sum()
    )
    out["suffix_diagnostics"] = suffix_info()
    target = result / "probe.json"
    target.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(target, digest(target))


if __name__ == "__main__":
    main()
