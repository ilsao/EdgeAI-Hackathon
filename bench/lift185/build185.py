"""Build a standalone two-file submission using the locked predecessor and development decisions."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch
from shared185 import HERE, OLD, folder
from smoke185 import frequency


def block(source, begin, end=None):
    data = (HERE / source).read_text()
    i = data.index(begin)
    return data[i:] if not end else data[i : data.index(end, i + len(begin))]


def program(config):
    source = (OLD / "compress.py").read_text()
    code = source[: source.index("    @torch.inference_mode()\n    def compress(")]
    init = "        self.params = {k: tensor.cuda() for k, tensor in asset.items()}"
    assert code.count(init) == 1
    code = code.replace(
        init,
        """        center=asset.pop("center")
        freq=asset.pop("freq")
        self.params = {k: tensor.cuda() for k, tensor in asset.items()}
        self.params["center"]=center
        self.params["enc"],self.params["dec"]=ans_tables(freq)""",
    )
    if "delayed" in config:
        code += (HERE / "encoder.inc").read_text()
    else:
        code += (HERE / "pilot.inc").read_text()
    code += source[source.index("    def finalize(") : source.index("def pack_bytes(")]
    old = "limit = (147456 * n) * 10 // (1780 if tight else 1752) - 1024"
    assert code.count(old) == 1
    code = code.replace(
        old,
        """limit = 1474560*n//1752 - 1024
        if tight==2 or (tight and weight>=0.5):
            limit=1474560*n//1920 - 16384
        elif tight:
            limit-=46*n
        elif weight>=0.5:
            limit-=DIRECT_CREDIT*n
        else:
            limit+=min(DELAY_CAP*n, DELAY_BONUS)""".replace(
            "DIRECT_CREDIT", str(config["credit"])
        )
        .replace("DELAY_CAP", str(config["bonus_cap"]))
        .replace("DELAY_BONUS", str(config["bonus"])),
    )
    code = code.replace("reserve = 16", "reserve = " + str(config["reserve"]))
    code = code.replace(
        "range(32 if extend else obj.steps)",
        "range(" + str(config["width"]) + " if extend else obj.steps)",
    )
    code += block("ans185.py", "def pack_bytes")
    code += source[source.index("def encode_delta") : source.index("def fit_cost")]
    code += block("pursuit185.py", "def design")
    code += block("plus185.py", "def exact_step", "def variants")
    if "delayed" not in config:
        code += block("probe185.py", "def groups", "def response")
        code += block("train185.py", "def adapt", "@torch.no_grad()")
        return code
    start = code.index("def pursue(")
    end = code.index("def exact_step(", start)
    code = (
        code[:start] + block("refine185.py", "def feedback", "def setup") + code[end:]
    )
    code = code.replace(
        "pursue(design(rec, width, count, emph), count, ridge, encode_delta)",
        "feedback(design(rec, width, count, emph), count, ridge)",
    )
    assert "pursue(" not in code
    code = code.replace(
        "local_logits, encode_delta, add_delta, continuation_fit",
        "local_logits, add_delta, continuation_fit",
    )
    code = code.replace(
        "local_logits,encode_delta,add_delta,continuation_fit",
        "local_logits,add_delta,continuation_fit",
    )
    policy = config["delayed"]
    code += block("../fit176/pair176.py", "def pair_scores", "def pair_delta")
    code += block("study185.py", "def pair_options", "def variants")
    if policy.endswith("_two"):
        code += block("two185.py", "def compact_pair")
    else:
        code += block("../fit176/pair176.py", "def pair_delta")
    if policy in ("teacher", "broad"):
        code += block("../fit176/broad176.py", "def broad_basis")
        code += block("online185.py", "def challenges", "def variants")
    code += "\n\ndef select_delayed(obj,kv,ids,rec,count,probe):\n"
    if policy in ("teacher", "broad"):
        code += "    candidates=shortlist(obj,kv,ids,rec,count,probe)\n"
        if policy == "teacher":
            code += "    return min(candidates,key=lambda row:row[0])[2]\n"
        else:
            code += "    return min([candidates[0],*candidates[3:]],key=lambda row:row[0]+row[1])[2]\n"
    else:
        key = policy.removesuffix("_two")
        fn = "compact_pair" if policy.endswith("_two") else "pair_delta"
        code += f"    return {fn}(rec,kv,pair_options(rec,kv,probe)[{key!r}],count)\n"
    code += "\n\ndef restore_delayed(layers,block):\n"
    if policy.endswith("_two"):
        code += "    return compact_add(layers,block)\n"
    else:
        code += "    return pair_apply(layers,block,1.0) if block[0].ndim==1 else add_delta(layers,block)\n"
    code = code.replace("        else:\n            limit+=min(0*n, 0)", "")

    return code


def build(config, where):
    where = Path(where)
    where.mkdir(exist_ok=False, parents=True)
    lock = json.loads((HERE.parent / "fit176/fit176.json").read_bytes())
    for key, value in lock.items():
        assert hashlib.sha256((OLD / key).read_bytes()).hexdigest() == value
    asset = torch.load(OLD / "assets.pt", weights_only=True, map_location="cpu")
    calib = torch.load(folder("1024264") / "stats.pt", weights_only=True)
    asset.update(center=calib["center"], freq=frequency(calib))
    torch.save(asset, where / "assets.pt")
    script = where / "compress.py"
    script.write_text(program(config))
    ruff = Path(os.environ["KV_WORK"]) / "uv-cache/archive-v0/lmR6oL3KjgmbwysZ/bin/ruff"
    subprocess.run([str(ruff), "format", str(script)], check=True)
    subprocess.run([str(ruff), "check", str(script)], check=True)
    assert (
        script.stat().st_size <= 2**20
        and (where / "assets.pt").stat().st_size <= 100 * 2**20
    )
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in where.iterdir()}


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "pilot":
        options = {"reserve": 16, "bonus": 0, "bonus_cap": 0, "credit": 78, "width": 32}
        print(build(options, folder() / "pilot"))
    else:
        options = json.loads((HERE / "selection.json").read_bytes())["config"]
        dest = OLD.parent / "lift185"
        hashes = build(options, dest)
        with (HERE / "lift185.json").open("x") as out:
            out.write(json.dumps(hashes, indent=2) + "\n")
        print(hashes)
