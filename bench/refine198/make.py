"""Assemble the selected codec. This build script is not part of the submission."""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "highrate" / "submissions"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def part(name, start, end):
    s = (HERE / name).read_text()
    v = s[s.index(start) : s.index(end, s.index(start) + 1)]
    return (
        v.replace("    g = obj.finalize.__globals__\n", "")
        .replace('g["shared"]', "shared")
        .replace('g["rotary"]', "rotary")
    )


def build():
    source = SUB / "spectrum197"
    lock = json.loads((HERE.parent / "spectrum197/spectrum197.json").read_text())
    assert all(digest(source / f) == h for f, h in lock.items())
    cfg = json.loads((HERE / "release.json").read_text())
    raw = (source / "compress.py").read_text()
    assert cfg["direct"] == "prior" and cfg["delayed"] == "consistent"
    raw = raw.replace(
        "cov = cov + collect(restored, kv, readbacks(self, kv, ids))",
        "echoes = readbacks(self, kv, ids)\n            cov = cov + collect(restored, kv, echoes)",
    )
    raw = raw.replace(
        "        packet = compact_wire(self, wire, payload), block, direct",
        """            live = apply(restored,block,1.)
            pred = cross_layers(self,payload,live,transfer_weights(self.params))
            choices = transfer_tests(kv,live,pred,probes,echoes)
            del live,pred,restored,cov,echoes
        wire = compact_wire(self,wire,payload)
        if not direct and block is not None:
            wire=record_choice(wire,choices)
        packet = wire, block, direct""",
    )
    raw = raw.replace(
        "        return unpack_exact(self, (packet[0], None))[0]",
        """        data=packet[0] if packet[2] else read_choice(packet[0])[0]
        return unpack_exact(self, (data, None))[0]""",
    )
    raw = raw.replace(
        "        layers = self.recover(self.inner_packet(packet))",
        "        data = self.inner_packet(packet)\n        layers = self.recover(data)",
    )
    raw = raw.replace(
        "        return apply(layers, packet[1], 1.0)",
        """        layers=apply(layers,packet[1],1.0)
        pred=cross_layers(self,data,layers,transfer_weights(self.params))
        choice=packet[0][-1][1].signbit().squeeze(-1).cuda()
        return insert(layers,pred,choice)""",
    )
    raw += "\n\n" + part(
        "../factor193/thermal_dev.py", "def groups(", "def thermal_fit("
    )
    raw += part("cross_train.py", "def scale_head(", "def target(")
    raw += part("cross_fit.py", "def unpack(", "def metrics(").replace(
        "def unpack(", "def transfer_weights("
    )
    raw += part("cross_dev.py", "def cross_layers(", "def variants(")
    gates = part("select_dev.py", "def transfer_tests(", "def variants(")
    raw += (
        gates[: gates.index("    gain, square, likelihood")]
        + """    gain, _, likelihood=tests.unbind(-1)
    return (gain.amin(-1)>0)&(likelihood.sum(-1)>0)


"""
        + gates[gates.index("def record_choice(") :]
    )
    assert "__globals__" not in raw
    return raw


if __name__ == "__main__":
    name = sys.argv[1]
    assert name == "refine198"
    dst = SUB / name
    dst.mkdir(exist_ok=True)
    assert not (HERE / "locked.json").exists()
    if len(sys.argv) == 2:
        (dst / "compress.py").write_text(build())
        assets = (
            Path(os.environ.get("KV_WORK", f"/work/{os.environ['USER']}/edgeai-kv"))
            / "refine198/1026875/assets.pt"
        )
        assert (
            digest(assets) == json.loads((HERE / "release.json").read_bytes())["assets"]
        )
        shutil.copyfile(assets, dst / "assets.pt")
    else:
        lock = {k: digest(dst / k) for k in ("compress.py", "assets.pt")}
        print(lock)
        (HERE / (name + ".json")).write_text(json.dumps(lock, indent=2) + "\n")
