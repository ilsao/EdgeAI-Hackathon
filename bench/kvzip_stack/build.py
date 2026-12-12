"""Generate self-contained contest and research modules from the frozen reference kernels."""
import ast
import sys
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/"highrate"/"kvzip_stack"
GUARD=ROOT/"diagnostic_submissions/razor_guarded"

def definition(path,name,parent=None):
    source=path.read_text()
    nodes=ast.parse(source).body
    if parent:
        nodes=next(n for n in nodes if getattr(n,"name",None)==parent).body
    node=next(n for n in nodes if getattr(n,"name",None)==name)
    start=min([node.lineno,*[d.lineno for d in getattr(node,"decorator_list",[])]])
    return "\n".join(source.splitlines()[start-1:node.end_lineno])

def make_source(native):
    old=GUARD/"compress.py"
    template=ROOT/"highrate/template/compress.py"
    wire=ROOT/"bench/guard_entropy.py"
    imports="""from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import math
import zlib
import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache"""
    method=definition(template,"importance","KVCompressor")
    start,end=method.index('        if self.cfg'),method.index('        ids=')
    method=method[:start]+method[end:]
    cls=(HERE/"codec_body.inc").read_text().replace("    def legacy_scores",definition(old,"budgets","KVCompressor")+"\n\n"+method+"\n\n    def legacy_scores")
    ranking=definition(old,"select_positions").replace("def select_positions(key, query, heads, count):","def legacy_rank(key, query, heads):")
    ranking=ranking[:ranking.index("    tail =")]+ranking[ranking.index("    window ="):]
    ranking=ranking.replace("    window =", "    groups=key.shape[1]\n    window =",1)
    ranking=ranking[:ranking.index("    prefix =")]+"    return F.pad(score[0],(0,recent))"
    kernels=[definition(old,n) for n in ("fit_coefficients","right_streams","restore_right","reconstruct","page_errors","encode_factors","decode_factors","bits_pack","bits_unpack","byte_rows","quant_rows","restore_rows")]
    raw="def seal(tensor,pool):\n    return tensor.contiguous().cpu()\n\ndef unseal(packet,dtype,pool):\n    return packet.to(device='cuda',dtype=dtype)"
    engine=(HERE/"wire.inc").read_text()
    if native:
        imports+="\nimport ctypes as ct"
        engine+="\n\n"+definition(ROOT/"research_submissions/guard_field_zstd/compress.py","Library")+"\n\nWireLibrary = Library"
    else:
        engine+="\n\nWireLibrary = DeflateLibrary"
    return "\n\n".join([imports,cls,ranking,raw,*kernels,definition(wire,"field_layout"),definition(wire,"restore_fields"),engine])+"\n"

def build_single_deflate(winner):
    """Mirror the native single-frame layout using only the submission-safe backend."""
    src = OUT/winner/"deflate"
    dest = OUT/winner/"deflate_joint"
    dest.mkdir(parents=True,exist_ok=True)
    program = (src/"compress.py").read_text()
    needle = 'if mode=="zstd":'
    assert program.count(needle) == 2
    (dest/"compress.py").write_text(program.replace(needle, 'if mode=="deflate_joint":'))
    assets = torch.load(src/"assets.pt",weights_only=True)
    assets["stack"]["wire"] = "deflate_joint"
    torch.save(assets,dest/"assets.pt")


def configs(winner=None):
    dev={"g1":("sequential",.9),"g2_50":("joint",.5),"g2_30":("joint",.3),"g2_20":("joint",.2)}
    cfg={n:dict(stage=s,keep=r,selector="kvzip",razor=True,pages=True,precision="factor_mix") for n,(s,r) in dev.items()}
    if winner:
        for arm,update in {"g3_old":dict(selector="legacy"),"g3_no_razor":dict(razor=False),"g3_dense":dict(pages=False),"g3_int4":dict(precision="factor_int4")}.items():
            cfg[arm]={**cfg[winner],**update}
    return cfg

def build(winner=None, only_ablation=False):
    assets=torch.load(GUARD/"assets.pt",weights_only=True)
    for wire in ("deflate","zstd","field_zstd"):
        src=make_source(wire!="deflate")
        ast.parse(src)
        for name,config in configs(winner).items():
            if only_ablation and not name.startswith("g3"):continue
            if name.startswith("g3") and wire!="deflate":continue
            folder=OUT/name/wire
            folder.mkdir(parents=True,exist_ok=True)
            (folder/"compress.py").write_text(src)
            torch.save({**assets,"stack":{**config,"wire":wire}},folder/"assets.pt")
if __name__=="__main__": build(*sys.argv[1:])
