"""Materialize only the chosen submission, using the verified unmodified asset."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "highrate/submissions"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def section(path, a, b=None):
    txt = (HERE / path).read_text()
    return (
        txt[txt.index(a) : None if b is None else txt.index(b, txt.index(a))] + "\n\n"
    )


def render(direct, delayed):
    src = ROOT / "lift185"
    prev = json.loads((HERE.parent / "lift185/lift185.json").read_bytes())
    assert all(sha(src / k) == v for k, v in prev.items())
    text = (src / "compress.py").read_text()
    if direct == "short":
        text = (
            text[: text.index("def estimate_teacher")]
            + section("output.py", "def greedy_reference", "class Identity")
            + text[text.index("def pair_scores") :]
        )
    elif direct == "prefix":
        text = (
            text[: text.index("def measure(")]
            + section("wide.py", "def measure(", "def estimate_teacher")
            + text[text.index("def fit(") :]
        )
        text = (
            text[: text.index("def estimate_teacher")]
            + section("wide.py", "def estimate_teacher", "class Identity")
            + text[text.index("def pair_scores") :]
        )
    else:
        assert direct == "lift185"
    if delayed in ("keys", "single"):
        factor = 2.0 if delayed == "keys" else 1.0
        text = text[: text.index("def pair_scores(")] + section(
            "correct.py", "def distortion", "def variants"
        )
        text += f"""def select_delayed(obj,kv,ids,rec,count,probe):
    errors=distortion(rec,kv,probe)
    return single_stream(rec,kv,priority(errors,0.5,{factor},0),count)

def restore_delayed(layers,block):
    return single_add(layers,block)
"""
    elif delayed == "high":
        code = (
            section("latent.py", "def weighted", "def variants")
            .replace("    g = obj.finalize.__globals__\n", "")
            .replace('g["deproject"]', "deproject")
        )
        text += "\n" + code
        old = "                payload = replace(payload, lloyd(codes + 0.35 * dz))"
        assert old in text
        text = text.replace(
            old,
            old
            + """
                scores = self.select(state[0], 0.5).float().clamp_min(0)
                w = (scores / scores.mean((0, 1), True).clamp_min(1.e-10)).clamp(.05,60)
                raw = normalized(self, payload[0][0][1])
                change=weighted(self,kv,self.recover(payload),w)
                payload=replace(payload,lloyd(raw+.35*change))""",
        )
    elif delayed == "peak":
        text = text[: text.index("def compact_pair")] + section(
            "../fit176/pair176.py", "def pair_delta"
        )
        text += """
def select_delayed(obj,kv,ids,rec,count,probe):
    return pair_delta(rec,kv,pair_options(rec,kv,probe)["peak"],count)
def restore_delayed(layers,block):
    return pair_apply(layers,block,1.0)
"""
    else:
        assert delayed == "lift185"
    assert "__globals__" not in text
    return text


def write():
    choice = json.loads((HERE / "selection.json").read_bytes())
    text = render(choice["direct"], choice["delayed"])
    target = ROOT / "pool185"
    target.mkdir(exist_ok=False)
    (target / "compress.py").write_text(text)
    shutil.copyfile(ROOT / "lift185/assets.pt", target / "assets.pt")


def record():
    folder = ROOT / "pool185"
    lock = {p.name: sha(p) for p in sorted(folder.iterdir())}
    assert set(lock) == {"assets.pt", "compress.py"}
    assert lock["assets.pt"] == sha(ROOT / "lift185/assets.pt")
    with (HERE / "pool185.json").open("x") as file:
        file.write(json.dumps(lock, indent=2) + "\n")
    print(lock)


if __name__ == "__main__":
    if sys.argv[1] == "write":
        write()
    elif sys.argv[1] == "record":
        record()
    else:
        raise ValueError(sys.argv)
