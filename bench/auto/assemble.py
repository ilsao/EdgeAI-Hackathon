"""Produce one self-contained, frozen submission; no extra state is needed in decode."""

import ast
import shutil

from poolio import HERE, POOL, REPO, freeze, read, sha, write

BENCH = HERE.parent
REF = BENCH / "residual202"
SUB = REPO / "highrate/submissions"


def code_for(cfg, arm):
    plugin = POOL / "bundles" / cfg["hash"] / "candidate.py"
    assert sha(plugin) == cfg["code"] and arm in cfg["arms"]
    codec = plugin.read_text()
    if any(
        isinstance(n, ast.Name) and n.id == "FULL_CODEC"
        for n in ast.walk(ast.parse(codec))
    ):
        raise ValueError(
            "Full-codec research requires its own two-file export before verification"
        )
    base = SUB / "refine198"
    assert all(sha(base / k) == h for k, h in cfg["version"].items())
    code = (base / "compress.py").read_text()

    def once(a, b):
        nonlocal code
        assert code.count(a) == 1, a
        code = code.replace(a, b)

    once(
        "            del live, pred, restored, cov, echoes",
        "            current = insert(live,pred,choices)\n            del live,pred,restored,cov",
    )
    once(
        "        assert archive_size(packet) * 1851 <= n * 1474560",
        f"""        baseline = flatten_fields(packet)
        if not direct:
            room=1474560*n//1754 - archive_size(baseline)-4096
            if room>0:
                if block is None:
                    current=self.recover(payload)
                    echoes=readbacks(self,kv,ids)
                ctx = PrefixData()
                ctx.kv,ctx.ids,ctx.n,ctx.layers=kv,ids,n,current
                ctx.obj,ctx.g,ctx.queries=self,available_functions(),queries
                ctx.mask,ctx.room,ctx.shared=groups(payload),room,{{}}
                ctx.probes,ctx.echoes=probes,echoes
                extra=pool_encode(ctx,{arm!r})
                if extra is not None:
                    candidate=flatten_fields((*packet,extra))
                    if archive_size(candidate)*175<=147456*n:
                        return candidate
        packet=baseline
        assert archive_size(packet)*175<=147456*n""",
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
        if len(packet)==4:
            return pool_decode(layers,packet[3],groups(data),available_functions())
        return layers""",
    )
    pack = (BENCH / "tangent199/compact.py").read_text()
    code += (
        "\n" + pack[pack.index("def flatten_fields(") : pack.index("def verify_pack(")]
    )
    codec = codec.replace("def encode(", "def pool_encode(").replace(
        "def decode(", "def pool_decode("
    )
    code += """
class PrefixData:
    pass

def available_functions():
    return {"rotary":rotary,"scale_head":scale_head,"quantize":quantize}
"""
    final = code + "\n" + codec
    compile(final, "compress.py", "exec")
    assert len(final.encode()) < 2**20
    return final


def assemble(cfg, arm, name):
    here = BENCH / name
    dest = SUB / name
    for p in (dest, here / "results"):
        p.mkdir(parents=True, exist_ok=True)
    code = code_for(cfg, arm)
    if (here / "locked.json").exists():
        assert (dest / "compress.py").read_text() == code
        return
    (dest / "compress.py").write_text(code)
    shutil.copyfile(SUB / "refine198/assets.pt", dest / "assets.pt")
    assert {p.name for p in dest.iterdir()} == {"compress.py", "assets.pt"}
    lock = {p.name: sha(p) for p in dest.iterdir()}
    write(here / (name + ".json"), lock)
    write(here / "experiment.json", {"arm": arm, "cfg": cfg})
    for filename in (
        "balance.json",
        "balance.py",
        "validation.py",
        "quick.py",
        "quick_report.py",
    ):
        shutil.copyfile(REF / filename, here / filename)
    source = (REF / "verify.py").read_text()
    lo = source.index("                gaps, large, scales, code = packet[3]")
    hi = source.index("            if len(packet) == 4 and packet[2]:", lo)
    (here / "verify.py").write_text(
        source[:lo]
        + "                assert isinstance(packet[3],tuple)\n"
        + source[hi:]
    )
    return lock


def seal(name):
    here = BENCH / name
    lock = read(here / (name + ".json"))
    report = read(here / "results" / (name + "-verify.json"))
    assert report["hashes"] == lock and len(report["cases"]) == 7
    assert all(x["total"] < 60 and x["ratio"] >= 175 for x in report["cases"])
    paths = [k for k in here.iterdir() if k.is_file() and k.name != "locked.json"]
    prev = read(REF / "locked.json")
    for k, h in prev["files"].items():
        if k.startswith("../"):
            assert sha(REF / k) == h
    files = {p.name: sha(p) for p in paths}
    files.update({k: h for k, h in prev["files"].items() if k.startswith("../")})
    files["results/" + name + "-verify.json"] = sha(
        here / "results" / (name + "-verify.json")
    )
    files["../residual202/results/agnostic.json"] = sha(REF / "results/agnostic.json")
    write(here / "locked.json", {"files": files, "version": name, "sha256": lock})
    return freeze(lock)
