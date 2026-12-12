"""Assemble two fully independent submissions from the calibrated PQ8/6 pipeline."""

import ast
import hashlib
import io
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import books
from common import ROOT, WORK
from evaluate import codec


def source(name):
    text = (ROOT / "highrate/submissions/latent/compress.py").read_text()
    alg = (here / "books.py").read_text()
    methods = ast.parse(alg).body
    parts = [
        ast.get_source_segment(alg, node)
        for node in methods
        if isinstance(node, ast.FunctionDef)
        and node.name in ("coordinates", "quantize")
    ]
    import textwrap

    start = text.index("    def coordinates(")
    end = text.index("    @torch.inference_mode()", start)
    text = (
        text[:start] + textwrap.indent("\n\n".join(parts), "    ") + "\n\n" + text[end:]
    )
    text = text.replace(
        'self.groups = (128 // self.params["keys"].size(2), 16)',
        """# Eight key groups and six value groups. Invert a calibration
        # matrix, independent of model weights or any per-document data.
        self.groups = (16, 21)
        self.params["inverse"] = torch.linalg.inv(self.params["basis"].float()).half()""",
    )
    if name == "broad100":
        text = text.replace("ratio = 171.0", "ratio = 101.0")
    assert "torch.linalg.inv(" in text and "rotate" in text
    return text


def asset():
    obj = codec(ROOT / "highrate/submissions/latent/compress.py", 1, None, None)
    books.use(obj, "1x8x6")
    raw = torch.load(WORK / "broad" / "1018500" / "proj0.pt", weights_only=True)
    params = {
        k: v.cpu().contiguous().clone()
        for k, v in obj.params.items()
        if k not in {"map", "inverse"}
    }
    for k in ("axis", "step"):
        params[k] = raw[k][..., :256].contiguous().clone()
    buf = io.BytesIO()
    torch.save(params, buf)
    return buf.getvalue()


def run():
    blob = asset()
    assert len(blob) <= 100 * 2**20
    for name in ("broad", "broad100"):
        directory = ROOT / "highrate/submissions" / name
        assert not (here.parent / name / "freeze.json").exists()
        directory.mkdir(exist_ok=True)
        (directory / "compress.py").write_text(source(name))
        (directory / "assets.pt").write_bytes(blob)
        print(name, len(blob), hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    run()
