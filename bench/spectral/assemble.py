"""Derive the standalone module from the measured kernels, without any helper imports."""

import ast
from pathlib import Path

here = Path(__file__).resolve().parent
target = here.parents[1] / "highrate/submissions/spectral"
previous = target.parent / "latent"


def kernel(module, key):
    code = (here / (module + ".py")).read_text()
    fn = next(
        n
        for n in ast.parse(code).body
        if isinstance(n, ast.FunctionDef) and n.name == key
    )
    return ast.get_source_segment(code, fn)


def generate(config):
    assert not (here / "freeze.json").exists()
    code = (previous / "compress.py").read_text()
    dim = config["dim"]
    name = config["method"]
    helpers = []

    def edit(src, dst):
        nonlocal code
        assert code.count(src) == 1, src
        code = code.replace(src, dst)

    edit("dim = 256", f"dim = {dim}")
    edit("ratio = 171.0", f"ratio = {config['ratio']}")
    edit("gain = (1.0, 1.0)", f"gain = {tuple(config['gain'])!r}")
    edit(
        'self.groups = (128 // self.params["keys"].size(2), 16)',
        f"self.groups = {tuple(config['groups'])!r}",
    )
    if dim != 256:
        edit(
            "ratio = 1 / (1 / ratio - 136 / 147456)",
            "ratio = 1/(1/ratio-(self.dim-256)*(0.5+2/64)/147456)\n        ratio = 1/(1/ratio-136/147456)",
        )
        edit(
            "four FP16 steps cost 136 bytes",
            "FP16 steps cost 17/32 bytes per component",
        )
    if name.startswith(("joint", "vote", "power", "narrow")):
        helpers.extend([kernel("precision", "evidence"), kernel("precision", "shift")])
        edit(
            "        mask = self.select(scores, ratio)",
            """        # Predict the benefit of coding the measured residual at each position.
        feat=evidence(self, kv, scores)
        adj=shift(feat,self.params["precision"]).clamp(-4,4)
        new=scores*adj.exp()
        rel=new[:,:,4:-4].mean(-1,True)/scores[:,:,4:-4].mean(-1,True).clamp_min(1e-10)
        mask=self.select(new*rel.pow(1.5),ratio)""",
        )
    wrappers = ""
    if name.startswith("vote"):
        helpers.append(kernel("means", "vote"))
        edit(
            "def compress(self, kv, queries, info):",
            "def encode_base(self,kv,queries,info):",
        )
        edit("def decompress(self, compressed):", "def decode_base(self,compressed):")
        wrappers = """
    @torch.inference_mode()
    def compress(self,kv,queries,info):
        # Send only equality groups within this article, numbered from zero.
        x=torch.as_tensor(info["input_ids"]).reshape(-1)
        _,labels=torch.unique(x,return_inverse=True)
        return self.encode_base(kv,queries,info),labels.short().cpu()

    @torch.inference_mode()
    def decompress(self,compressed):
        payload,labels=compressed
        blob,side=payload
        n=len(labels)
        mask=torch.from_numpy(np.unpackbits(np.frombuffer(zlib.decompress(blob[3].numpy()),dtype=np.uint8))).view(36,8,n).cuda().bool()
        bits=torch.frombuffer(bytearray(zlib.compress(bytes(36*n))),dtype=torch.uint8)
        empty=([[0]*8 for _ in range(36)],blob[1],blob[2],bits,*blob[4:])
        return vote(self.decode_base(payload),self.decode_base((empty,side)),mask,labels,ALPHA)
""".replace("ALPHA", name[4:])
    if name.startswith("narrow"):
        helpers.extend(
            [kernel("posterior", "unpacked_axis"), kernel("posterior", "infer")]
        )
        edit(
            '        axis, step = self.params.pop("axis"), self.params.pop("step")',
            """        self.params["extra"]=unpacked_axis(self.params.pop("packed"),self.params.pop("extra_step"))
        axis, step = self.params.pop("axis"), self.params.pop("step")""",
        )
        edit("def decompress(self, compressed):", "def decode_base(self,compressed):")
        wrappers = """
    @torch.inference_mode()
    def decompress(self,compressed):
        return infer(self,self.decode_base(compressed),compressed,STRENGTH)
""".replace("STRENGTH", name[6:])
    if wrappers:
        edit(
            "    def pack(self, kv, scores, ratio):",
            wrappers + "\n    def pack(self, kv, scores, ratio):",
        )
    code += "\n\n" + "\n\n".join(helpers) + "\n"
    ast.parse(code)
    target.mkdir(exist_ok=True)
    (target / "compress.py").write_text(code)
