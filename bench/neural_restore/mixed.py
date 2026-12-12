"""Export head-metadata-free asymmetric K/V scalar initial rates for a selected RestoreKV codec."""
import argparse
import os
from pathlib import Path
import torch

def build(directory,kbits,vbits):
    if kbits not in (2,3,4) or vbits not in (2,3,4):
        raise ValueError((kbits,vbits))
    source=directory/"compress.py"
    dst=directory.parent/(directory.name+f"-K{kbits}V{vbits}")
    dst.mkdir(exist_ok=True)
    text=source.read_text()
    encoder='scalar(x,self.cfg["bits"],j==0)'
    decoder='bits=self.cfg["bits"]'
    assert text.count(encoder)==1 and text.count(decoder)==1
    text=text.replace(encoder,'scalar(x,self.cfg["kv_bits"][j],j==0)').replace(decoder,'bits=self.cfg["kv_bits"][j]')
    (dst/"compress.py").write_text(text)
    state=torch.load(directory/"assets.pt",weights_only=True)
    state["config"]["kv_bits"]=(kbits,vbits)
    torch.save(state,dst/"assets.pt")
    return dst

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("parent");ap.add_argument("kbits",type=int);ap.add_argument("vbits",type=int)
    a=ap.parse_args()
    print(build(Path(os.environ["KV_WORK"])/"neural_restore/variants"/a.parent,a.kbits,a.vbits))
