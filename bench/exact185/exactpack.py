"""Use the exact fit176 encoder and decoder with a different serialization format."""

import hashlib
import json
import sys

import torch
from edgefit import HERE, folder
from shared185 import OLD

DEST = OLD.parent / "exact185"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def base(name):
    p = OLD.parent / name
    meta = json.loads((HERE.parent / name / (name + ".json")).read_bytes())
    assert all(digest(p / k) == v for k, v in meta.items())
    return p


def export(job):
    fit = base("fit176")
    lift = base("lift185")
    x = (fit / "compress.py").read_text()
    code = (lift / "compress.py").read_text()
    part = (HERE / "roundtrip185.py").read_text()
    x = x.replace(
        "        self.params = {k: tensor.cuda() for k, tensor in asset.items()}",
        """        center = asset.pop("center")
        freq = asset.pop("freq")
        predictor = asset.pop("predictor")
        self.params = {k: tensor.cuda() for k, tensor in asset.items()}
        self.params.update(center=center,predictor=predictor)
        self.params["enc"],self.params["dec"]=ans_tables(freq)""",
    )
    x = x.replace(
        "        return packet\n\n    def encode_packet",
        """        # Only recode the serialized fields after the original budget decisions.
        return pack_exact(self,unpack_wire(packet[0]),packet[1])

    def encode_packet""",
    )
    x = x.replace(
        "        return unpack_wire(packet[0])",
        "        return unpack_exact(self,packet)[0]",
    )
    x = x.replace(
        "        layers = self.recover(self.inner_packet(packet))\n        block = packet[1]",
        """        data,block=unpack_exact(self,packet)
        layers=self.recover(data)""",
    )
    x += "\n\n" + code[code.index("def ans_tables") : code.index("def edge_encode")]
    x += (
        code[code.index("def scale_encode") : code.index("def unwire185")]
        .replace(
            'edge_blob = edge_encode(edge, obj.params["center"])', "edge_blob = None"
        )
        .replace("counts, edge, s, mask", "counts, _edge, s, mask")
    )
    x += "\n" + part[part.index("def standardize_bytes") : part.index("def examine")]
    assert "return pack_exact(self," in x and "data,block=unpack_exact(self," in x
    asset = torch.load(lift / "assets.pt", weights_only=True, map_location="cpu")
    prev = torch.load(fit / "assets.pt", weights_only=True, map_location="cpu")
    assert all(torch.equal(v, asset[k]) for k, v in prev.items())
    asset["predictor"] = torch.load(folder(job) / "predictor.pt", weights_only=True)
    DEST.mkdir(exist_ok=False)
    torch.save(asset, DEST / "assets.pt")
    (DEST / "compress.py").write_text(x)
    print("asset bytes", (DEST / "assets.pt").stat().st_size)
    assert (DEST / "assets.pt").stat().st_size <= 100 * 2**20


def record():
    meta = {p.name: digest(p) for p in sorted(DEST.iterdir())}
    assert set(meta) == {"compress.py", "assets.pt"}
    with (HERE / "exact185.json").open("x") as f:
        f.write(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(sys.argv[2])
    elif sys.argv[1] == "record":
        record()
