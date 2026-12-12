"""Reproduce the standalone encoder and decoder from a single development choice."""

import json
import shutil
import sys
from pathlib import Path

from build import ROOT, sha
from choose176 import final_choice
from full176 import BROAD, PAIR

HERE = Path(__file__).resolve().parent
SRC = ROOT / "highrate/submissions/project175"
DEST = SRC.with_name("fit176")


def once(src, a, b):
    assert src.count(a) == 1, a
    return src.replace(a, b)


def section(file, left, right=None):
    src = (HERE / file).read_text()
    a = src.index(left)
    return src[a : src.index(right, a + len(left)) if right else None]


def build(choice):
    source = (SRC / "compress.py").read_text()
    split = choice["delayed"]["selected"]
    online = choice["online"]
    # Preserve the original decoder as the inner reconstruction function.
    source = once(
        source, "def decompress(self, payload):", "def recover(self, payload):"
    )
    source = once(source, "self.decompress(payload)", "self.recover(payload)")
    source = once(
        source,
        "def allocate(self, kv, scores, side, residual, stats, budget, weight):",
        "def allocate(self, kv, scores, side, residual, stats, budget, weight, tight):",
    )
    source = once(source, "// 1752 - 1024", "// (1780 if tight else 1752) - 1024")
    source = once(
        source,
        "core = self.allocate(kv, *state, peaks, budget, weight)",
        "core = self.allocate(kv, *state, peaks, budget, weight, tight)",
    )
    source = once(
        source,
        "    def compress(self, kv, queries, info):",
        """    def compress(self, kv, queries, info):
        n=kv[0][0].size(2)
        packet=self.encode_packet(kv,queries,info,False)
        if archive_size(packet)*1766>1474560*n:
            # Atypical high-entropy stream. Reserve more bytes before coding.
            packet=self.encode_packet(kv,queries,info,True)
        assert archive_size(packet)*1766<=1474560*n
        return packet

    def encode_packet(self,kv,queries,info,tight):""",
    )
    source = once(
        source, "        peaks, observations, _width = measure(self, kv, ids)\n", ""
    )
    source = once(
        source,
        "        n = ids.numel()\n        budget =",
        f"""        peaks,observations,full,tokens = measure(self,kv,ids,{online} and weight>=0.5)
        n = ids.numel()
        budget =""",
    )
    source = (
        source[: source.index("def measure(obj,")]
        + section("online176.py", "def measure(", "def local_logits(")
        + source[source.index("def fit(layers, obs):") :]
    )
    tail = """
        wire=pack_wire(payload)
        count=capacity(wire,n)
        block=None
"""
    source += "\n\n" + section("wire176.py", "def archive_size(", "def capacity(")
    source += "\n\n" + section("full176.py", "def room(", "def make_blocks(").replace(
        "def room(", "def capacity("
    ).replace("size(wire)", "archive_size(wire)")
    source += "\n\n" + section("wire176.py", "def encode_delta(")
    if online:
        source += "\n\n" + section("solve176.py", "def continuation_fit(")
        source += "\n\n" + section("online176.py", "def local_logits(")
        tail += """
        if count and weight >= 0.5:
            block=online_fit(self,kv,self.recover(payload),tokens,observations,full,count)
"""
    decode = ""
    if split == "broad":
        source += "\n\n" + section("broad176.py", "def broad_basis(")
        args = BROAD[choice["pilot"]["broad"]["selected"]]
        tail += f"""
        if count and weight < 0.5:
            group=future_queries(self,kv,ids)
            state=broad_basis(self.recover(payload),kv,group,count)
            block=fit_broad(state,*{args!r})
"""
    elif split == "pair":
        source += "\n\n" + section("pair176.py", "def pair_scores(")
        expr, gain = PAIR[choice["pilot"]["pair"]["selected"]]
        tail += f"""
        if count and weight < 0.5:
            rec=self.recover(payload)
            err,peak,vd=pair_scores(rec,kv,future_queries(self,kv,ids))
            block=pair_delta(rec,kv,{expr},count)
"""
        decode = f"""
        if block is not None and block[0].ndim==1:
            return pair_apply(layers,block,{gain})
"""
    else:
        assert split == "project175"
    tail += (
        """
        return wire,block

    def inner_packet(self,packet):
        return unpack_wire(packet[0])

    @torch.inference_mode()
    def decompress(self,packet):
        layers=self.recover(self.inner_packet(packet))
        block=packet[1]
"""
        + decode
        + """
        return add_delta(layers,block)

"""
    )
    source = (
        source[
            : source.index(
                "        buf = io.BytesIO()\n        torch.save(payload, buf)"
            )
        ]
        + tail
        + source[source.index("    def finalize(") :]
    )
    source = once(
        source, "def queries(obj, kv, ids):", "def future_queries(obj, kv, ids):"
    )
    source = once(
        source,
        "in zip(kv, queries(obj, kv, ids)):",
        "in zip(kv, future_queries(obj, kv, ids)):",
    )
    return source


def main():
    lock = json.loads((HERE.parent / "project175/project175.json").read_bytes())
    assert all(sha(SRC / k) == v for k, v in lock.items())
    choice = final_choice(sys.argv[1])
    assert choice == json.loads((HERE / "selection.json").read_bytes())
    source = build(choice)
    compile(source, "compress.py", "exec")
    DEST.mkdir(exist_ok=False)
    (DEST / "compress.py").write_text(source)
    shutil.copyfile(SRC / "assets.pt", DEST / "assets.pt")
    print(DEST, choice)


if __name__ == "__main__":
    main()
