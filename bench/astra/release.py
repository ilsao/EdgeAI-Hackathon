"""Package a frozen codec for independent compressor and restoration processes."""
import argparse,hashlib,json
from pathlib import Path
from polish_build import polish
from build import SUB,swap
from freeze import fixed
from causal_build import causal
from field_build import code_only

ENCODED="""
def restore_device(x):
    # torch.save normally preserves the original CPU location. Tolerate
    # runtimes that remap every storage to CUDA before calling decompress.
    if isinstance(x,torch.Tensor):
        return x.cpu() if x.is_cuda else x
    if isinstance(x,tuple):
        return tuple(restore_device(item) for item in x)
    if isinstance(x,list):
        return [restore_device(item) for item in x]
    return x
"""

def finalize(raw,description):
    raw=causal(raw)
    for line in (
        "torch.tensor(cls, dtype=torch.uint8)",
        "torch.tensor(counts, dtype=torch.int32)",
        "torch.tensor([0, 1, 2, 3, n - 4, n - 3, n - 2, n - 1])",
        "torch.ones(len(index),dtype=torch.bool)",
    ):
        raw=swap(raw,line,line[:-1]+', device="cpu")')
    raw=swap(raw,"        return self.bridge_compress(kv, queries, info)\n",
             """        sdpa = torch.nn.attention
        backend = sdpa.SDPBackend
        with sdpa.sdpa_kernel([
            backend.FLASH_ATTENTION, backend.EFFICIENT_ATTENTION, backend.MATH
        ]):
            return self.bridge_compress(kv, queries, info)
""")
    code=swap(raw,"    def decompress(self, packet):","""    def decompress(self, packet):
        packet=restore_device(packet)""")
    code+=ENCODED
    code=polish(code)
    if code.startswith('"""'):
        code=code[code.index('"""',3)+3:].lstrip()
    header='"""'+description+'\n\nDerived from dxnn1u v13_r180 and the lossless v13_exact transport.\nStandalone Qwen3-8B KV compressor. The decoder needs only assets.pt\nand the packaged KV, without model access or a calibration corpus.\n"""\n'
    code=header+code
    compile(code,"compress.py","exec")
    return code

def release(target,parent,description,opts=None):
    source=SUB/parent
    raw=(source/"compress.py").read_text()
    if opts:
        raw=fixed(raw,opts)
    code=finalize(raw,description)
    if (SUB/target/"compress.py").exists():
        assert (SUB/target/"compress.py").read_text()==code
    code_only(target,code,parent)
    assert {file.name for file in (SUB/target).iterdir()}=={"compress.py","assets.pt"}
    result={}
    for f,bound in [("compress.py",2**20),("assets.pt",100*2**20)]:
        path=SUB/target/f
        assert path.stat().st_size<=bound
        result[f]=hashlib.sha256(path.read_bytes()).hexdigest()
    return result

if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("recipes",type=Path)
    recipes=json.loads(arg.parse_args().recipes.read_text())
    print(json.dumps({n:release(n,**spec) for n,spec in recipes.items()},indent=2))
