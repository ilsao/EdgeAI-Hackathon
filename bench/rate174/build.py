"""Build a standalone research codec against the immutable original."""

import hashlib
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
base = root / "highrate/submissions/final"
folder = root / "highrate/submissions" / sys.argv[1]
source = Path(__file__).resolve().parent
folder.mkdir(exist_ok=True)
text = (base / "compress.py").read_text()
assert (
    hashlib.sha256(text.encode()).hexdigest()
    == "4260a38274646e18ac88ab0bb902d42163a1d86a4538429b60e1571029544210"
)
text = text.replace(
    "        n = scores.size(-1)\n        # Interpolate", "        # Interpolate"
)
text = text.replace("import zlib", "import io\nimport zlib")
text = (
    text[: text.index("        # The byte budget")]
    + "        return scores\n\n"
    + text[text.index("    def coordinates") :]
)
text = text.replace("def compress(self,", "def prepare(self,")
text = (
    text[: text.index("        counts, edge, step, mask, kc, vc, kg, vg = self.pack(")]
    + """        return scores, side, residual

"""
    + (source / (sys.argv[1] + ".inc")).read_text()
    + "\n\n    @torch.inference_mode()\n    "
    + text[text.index("def decompress(self,") :].replace(
        "def decompress(self,", "def decode(self,"
    )
)
text = text.replace(
    "        mask = self.select(scores, ratio)",
    """        flat = torch.zeros_like(scores.flatten(), dtype=torch.bool)
        flat[scores.flatten().topk(ratio, sorted=False).indices] = True
        mask = flat.view_as(scores)""",
)
if "rank = self.select(scores)" in text:
    text = text.replace(
        "def select(self, scores, ratio):", "def select(self, scores):"
    ).replace("    ratio = 171.0\n", "")
    text = text.replace(
        "def pack(self, kv, scores, ratio):", "def pack(self, kv, scores, rows):"
    ).replace(".topk(ratio, sorted=False)", ".topk(rows, sorted=False)")
(folder / "compress.py").write_text(text)
if not (folder / "assets.pt").exists():
    shutil.copyfile(base / "assets.pt", folder / "assets.pt")
