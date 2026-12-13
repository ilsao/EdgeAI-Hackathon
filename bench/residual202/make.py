"""Assemble the selected codec. This build script is not part of the submission."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "highrate" / "submissions"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    source = SUB / "refine198"
    lock = json.loads((HERE.parent / "refine198/refine198.json").read_text())
    assert all(digest(source / f) == h for f, h in lock.items())
    cfg = json.loads((HERE / "release.json").read_text())
    sys.path.insert(0, str(HERE.parent / "timing"))
    from speed import apply_speed

    raw = apply_speed((source / "compress.py").read_text(), cfg["direct"])

    def once(a, b):
        nonlocal raw
        assert raw.count(a) == 1
        raw = raw.replace(a, b)

    mode = cfg["delayed"]
    assert mode in {"light", "value", "dual", "binary"}
    once("        del state, core", "        local = state[0]\n        del state, core")
    once(
        "            del live, pred, restored, cov, echoes",
        "            corrected = insert(live,pred,choices)\n            del live, pred, restored, cov, echoes",
    )
    once(
        "        wire = compact_wire(self, wire, payload)",
        "        if not direct and block is None:\n            corrected=self.recover(payload)\n        wire = compact_wire(self, wire, payload)",
    )
    once(
        "        assert archive_size(packet) * 1851 <= n * 1474560",
        f"""        if direct:
            packet=flatten_fields(packet)
        else:
            priority=residual_priority(self,kv,corrected,local,groups(payload)!=2,{mode in ("dual", "binary")})
            packet=residual_store(kv,corrected,packet,priority,1474560*n//{1830 if mode == "light" else 1754},{1 if mode == "binary" else 2})
        assert archive_size(packet)*1750<=n*1474560""",
    )
    once(
        "    def decompress(self, packet):",
        "    def decompress(self, packet):\n        packet=expand_fields(packet)",
    )
    once(
        """        if packet[1] is None:
            return layers
        layers = apply(layers, packet[1], 1.0)
        pred = cross_layers(self, data, layers, transfer_weights(self.params))
        choice = packet[0][-1][1].signbit().squeeze(-1).cuda()
        return insert(layers, pred, choice)""",
        """        if packet[1] is not None:
            layers=apply(layers,packet[1],1.0)
            pred=cross_layers(self,data,layers,transfer_weights(self.params))
            choice=packet[0][-1][1].signbit().squeeze(-1).cuda()
            layers=insert(layers,pred,choice)
            del pred
        return residual_apply(layers,packet[3]) if len(packet)==4 else layers""",
    )
    pack = (HERE.parent / "tangent199/compact.py").read_text()
    ext = (HERE / "displace.py").read_text()
    raw += (
        "\n\n"
        + pack[pack.index("def flatten_fields(") : pack.index("def verify_pack(")]
    )
    raw += "\n\n" + ext[ext.index("def residual_priority(") : ext.index("def refresh(")]
    return raw


if __name__ == "__main__":
    name = sys.argv[1]
    assert name == "residual202"
    dst = SUB / name
    dst.mkdir(exist_ok=True)
    assert not (HERE / "locked.json").exists()
    if len(sys.argv) == 2:
        (dst / "compress.py").write_text(build())
        assets = SUB / "refine198/assets.pt"
        assert (
            digest(assets) == json.loads((HERE / "release.json").read_bytes())["assets"]
        )
        shutil.copyfile(assets, dst / "assets.pt")
    else:
        lock = {k: digest(dst / k) for k in ("compress.py", "assets.pt")}
        print(lock)
        (HERE / (name + ".json")).write_text(json.dumps(lock, indent=2) + "\n")
