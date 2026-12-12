"""Assemble the offline two-file code from a frozen parent and a synthetic-only calibration."""

import ast
import hashlib
import io
import json
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "broad"))
sys.path.insert(0, str(here.parent))
import blend
from common import ROOT, WORK


def functions(file, names):
    s = (here.parent / "broad" / file).read_text()
    methods = {
        f.name: ast.get_source_segment(s, f)
        for f in ast.parse(s).body
        if isinstance(f, ast.FunctionDef)
    }
    return "\n\n".join(methods[k] for k in names)


def assemble():
    scale, alpha = map(float, sys.argv[1:])
    assert scale > 0 or alpha > 0
    for name, parent in (("blend", "broad"), ("blend100", "broad100")):
        directory = ROOT / "highrate/submissions" / name
        previous = directory.parent / parent
        assert not (here.parent / name / "freeze.json").exists()
        old = json.loads((here.parent / parent / "freeze.json").read_text())
        assert all(
            hashlib.sha256((previous / k).read_bytes()).hexdigest() == v
            for k, v in old.items()
        )
        asset = torch.load(previous / "assets.pt", weights_only=True)
        text = (previous / "compress.py").read_text()
        if alpha:
            old_return = "        return new * ratio.pow(1.5)"
            assert old_return in text
            text = text.replace(
                old_return,
                f"""        scores=new*ratio.pow(1.5)
        factor=({alpha}*distinctive(ids.reshape(-1).long())).exp()
        adjusted=scores*factor
        norm=scores[:,:,4:-4].mean(-1,True)/adjusted[:,:,4:-4].mean(-1,True).clamp_min(1.e-10)
        return adjusted*norm""",
            )
            text += "\n\n" + functions("distinct.py", ["distinctive"]) + "\n"
        if scale:
            asset["blend"] = blend.load(WORK / "broad" / "1018744", scale).cpu()
            marker = '            return adjust(layers, mask, self.params["adjust"])'
            assert marker in text
            text = text.replace(
                marker,
                """            layers=adjust(layers, mask, self.params["adjust"])
            return calibrated(components(self,compressed,layers),layers,self.params["blend"])""",
            )
            text += (
                "\n\n"
                + functions("blend.py", ["shared", "components", "calibrated"])
                + "\n"
            )
        buf = io.BytesIO()
        torch.save(asset, buf)
        raw = buf.getvalue()
        assert len(raw) <= 100 * 2**20 and len(text.encode()) <= 2**20
        directory.mkdir(exist_ok=True)
        (directory / "assets.pt").write_bytes(raw)
        (directory / "compress.py").write_text(text)
        print(name, len(raw), scale, alpha)


if __name__ == "__main__":
    assemble()
