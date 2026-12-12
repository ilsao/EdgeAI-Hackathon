"""Export just the development winner, preserving the existing packet decoder."""

import json
import shutil
import sys
from pathlib import Path

from build import ROOT, sha

HERE = Path(__file__).resolve().parent
SRC = ROOT / "highrate/submissions/route175"
DEST = SRC.with_name("project175")


def once(source, a, b):
    assert source.count(a) == 1
    return source.replace(a, b)


def source(recipe):
    control = (SRC / "compress.py").read_text()
    helper = (HERE / "shared_update.py").read_text()
    core = helper[helper.index("def normalized") : helper.index("def deproject")]
    # The three existing calls to rotary(..., inverse=True) and the development
    # helper use equivalent de-rotation. Use the same expression as in development.
    common = helper[helper.index("def deproject") : helper.index("def directions")]
    swap = helper[helper.index("def replace(") : helper.index("def attention_deltas")]
    core += common + swap
    if recipe["method"] == "moment":
        # Compute only the moment direction retained during development.
        core += helper[
            helper.index("def attention_deltas") : helper.index("def exact(")
        ]
        core += """
def refine(obj, kv, ids, packet):
    codes = normalized(obj, packet[0][0][1])
    restored = obj.decompress(packet)
    dz = attention_deltas(obj, kv, restored, queries(obj, kv, ids))[0]
    return replace(packet, lloyd(codes + 0.35 * dz))
"""
        insert = """        del state, peaks
        payload = self.finalize(kv, core, observations, weight)
        payload = refine(self, kv, ids, payload)"""
    else:
        sx, sy, vw = recipe["config"]
        rate = recipe["rate"]
        mix = recipe["mix"]
        # Specialize the development code to a single set of fixed parameters.
        update = helper[helper.index("def directions") : helper.index("def replace(")]
        update = once(update, "scores, peaks, configs):", "scores, peaks):")
        update = once(update, "len(configs), n", "n")
        if sx == sy == 0:
            update = (
                update[: update.index("        x = scores")]
                + update[update.index('        m = obj.params["map"]') :]
            )
            terms = "torch.ones_like(scores[i])"
        else:
            terms = f"x.pow({sx}) * y.pow({sy})"
        update = (
            update[: update.index("        for j, (sx")]
            + f"""
        w = {terms}
        w = torch.cat([w, {vw} * w])
        a = (err * w[:, :, None]).transpose(0, 1).reshape(n, -1)
        num += (a.bfloat16() @ m).float()
        denom += w.T.contiguous() @ diag
    dz = num / denom.clamp_min(0.03) / obj.params["sigma"]
    dz[:4] = 0
    dz[-4:] = 0
    return dz.clamp(-2, 2)
"""
        )
        if sx == sy == 0:
            update = once(update, "scores, peaks):", "scores):")
        core += update
        extra = ""
        if mix:
            core += "\n\n" + helper[helper.index("def exact(") :]
            extra = f" + {mix} * (exact(self, kv) - codes)"
        insert = f"""        scores = state[0]
        del state
        payload = self.finalize(kv, core, observations, weight)
        if weight < 0.5:
            # One bounded correction after the sparse residuals are fixed.
            # Only replace the shared INT4 block and its existing FP16 scales.
            codes = normalized(self, payload[0][0][1])
            dz = directions(self, kv, self.decompress(payload), scores{", peaks" if sx or sy else ""})
            payload = replace(payload, lloyd(codes + {rate} * dz{extra}))"""
    modified = once(
        control,
        """        del state, peaks
        payload = self.finalize(kv, core, observations, weight)""",
        insert,
    )
    return modified + "\n\n" + core


def main(job):
    reference = json.loads((HERE.parent / "response175/route175.json").read_bytes())
    assert all(sha(SRC / k) == v for k, v in reference.items())
    report = json.loads((HERE / "results" / (job + ".json")).read_bytes())
    assert report["dev"] == 240 and report["race"] == 1200
    method = report["best"]
    if method == "route175":
        print("Retain the sealed control. No export.")
        return
    options = {
        "light": ((0.25, 0.25, 2.0), 0.25, 0),
        "weak": ((0.25, 0.25, 2.0), 0.15, 0),
        "mild": ((0.1, 0.1, 1.5), 0.35, 0),
        "uniform2": ((0.0, 0.0, 1.0), 0.35, 0),
        "val": ((0.0, 0.0, 3.0), 0.35, 0),
        "combine": ((0.1, 0.1, 1.5), 0.25, 0.6),
        "moment": (None, 0.35, 0),
    }
    config, rate, mix = options[method]
    recipe = {"job": job, "method": method, "config": config, "rate": rate, "mix": mix}
    text = source(recipe)
    compile(text, "compress.py", "exec")
    DEST.mkdir(exist_ok=False)
    (DEST / "compress.py").write_text(text)
    shutil.copyfile(SRC / "assets.pt", DEST / "assets.pt")
    (HERE / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    print(DEST, recipe)


if __name__ == "__main__":
    main(sys.argv[1])
