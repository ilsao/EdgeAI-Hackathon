"""Assemble a portable submission from the tested encoder, without helper imports."""

import ast
import textwrap
from pathlib import Path

here = Path(__file__).resolve().parent
target = here.parents[1] / "highrate/submissions/latent"
target.mkdir(exist_ok=True)


def methods(source, names):
    code = source.read_text()
    module = ast.parse(code)
    content = {
        node.name: ast.get_source_segment(code, node)
        for node in module.body
        if isinstance(node, ast.FunctionDef)
    }
    return "\n\n".join(content[name] for name in names.split()).replace(
        "F.", "torch.nn.functional."
    )


source = (target.parent / "distill/compress.py").read_text()
header = source[
    source.index("import zlib") : source.index("    @torch.inference_mode()")
]
header = header.replace("    groups = (8, 16)", "    dim = 256\n    fill = 7")
header += """        self.groups = (128 // self.params["keys"].size(2), 16)
        axis,step = self.params.pop("axis"),self.params.pop("step")
        self.params["map"] = (axis*step).view(36,-1,self.dim).bfloat16()
"""
importance = source[
    source.index("    @torch.inference_mode()") : source.index("    def coordinates")
]
importance = importance.replace(
    "        return scores\n",
    """        # Calibrate local token importance and compensate for head normalization.
        adjust = gate(features(self, kv, scores), self.params["gate"])
        new = scores * adjust.clamp(-4,4).exp()
        ratio = new[:,:,4:-4].mean(-1,True) / scores[:,:,4:-4].mean(-1,True).clamp_min(1e-10)
        return new * ratio.pow(1.5)
""",
)
importance = importance.replace(
    "        # Each retained row",
    """        # The 4-bit shared vector and four FP16 steps cost 136 bytes per token.
        ratio = 1/(1/ratio - 136/147456)
        # Each retained row""",
)
body = methods(here / "experiments.py", "coordinates quantize")
packet = methods(here / "residual.py", "compress decompress").replace(
    "shared.encode(", "encode("
)
packet = packet.replace(
    "def compress(", "@torch.inference_mode()\ndef compress("
).replace("def decompress(", "@torch.inference_mode()\ndef decompress(")
packet = packet.replace(
    "    return layers",
    """    if "adjust" in self.params:
        # The edge rows are skipped explicitly by adjust().
        return adjust(layers,mask,self.params["adjust"])
    return layers""",
)
packet = (
    packet.replace("kv,qs,info", "kv,queries,info")
    .replace("self,packet", "self,compressed")
    .replace("blob,side=packet", "blob,side=compressed")
)
packet = (
    packet.replace("kv, qs, info", "kv, queries, info")
    .replace("self, packet", "self, compressed")
    .replace("blob, side = packet", "blob, side = compressed")
)
pack = source[
    source.index("    def pack(") : source.index(
        "    @torch.inference_mode()\n    def decompress"
    )
]
restore = source[source.index("    def restore(") : source.index("\ndef observe(")]
helpers = [
    methods(here / (name + ".py"), functions)
    for name, functions in [
        ("gate", "features gate"),
        ("shared", "encode"),
        ("residual", "predicted"),
        ("adjust", "adjust"),
    ]
]
doc = '''"""Qwen3-8B KV codec with a shared sketch and sparse product-coded residuals.

One low-rank code per input position predicts all layers. The encoder replays
the article to prioritize residuals under a single global byte budget.
The decoder reconstructs every position using only packet data and the
fixed statistics learned from synthetic text and Python source.
"""'''
parts = [
    doc,
    header,
    importance,
    textwrap.indent(body, "    "),
    textwrap.indent(packet, "    "),
    pack,
    restore,
    *helpers,
]
code = "\n\n".join(parts) + "\n"
dest = target / "compress.py"
if (here / "freeze.json").exists():
    assert ast.dump(ast.parse(dest.read_text())) == ast.dump(ast.parse(code))
    print("Verified frozen submission AST")
else:
    dest.write_text(code)
