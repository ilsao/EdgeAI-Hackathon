"""Portable lossless bit-plane experiment; leave already packed INT3 code streams alone."""
import os
import shutil
import sys
from pathlib import Path

OUT=Path(os.environ["KV_WORK"])/"neural_restore/variants"
ENCODER='''
def entropy(t):
    buf = memoryview(t.contiguous().cpu().view(torch.uint8).numpy()).cast("B")
    if t.element_size() == 1 or len(buf)<256:
        wire = bytes([0]) + zlib.compress(buf, 1)
    else:
        data = np.frombuffer(buf, dtype=np.uint8)
        pad = -len(data) % 8
        padded = np.pad(data, (0,pad)).reshape(-1,1)
        planes = np.packbits(np.unpackbits(padded,axis=1).T, axis=1)
        wire = bytes([1+pad]) + zlib.compress(planes.tobytes(),1)
    return torch.frombuffer(bytearray(wire),dtype=torch.uint8)

def field_bytes(data):
    wire=memoryview(data.cpu().numpy())
    value=zlib.decompress(wire[1:])
    if wire[0]==0:
        return bytearray(value)
    pad=wire[0]-1
    planes=np.frombuffer(value,dtype=np.uint8).reshape(8,-1)
    buf=np.packbits(np.unpackbits(planes,axis=1).T,axis=1).flatten()
    return bytearray(buf[:len(buf)-pad])

'''
def build(name):
    src=OUT/name;dest=OUT/(name+"-planes")
    dest.mkdir(exist_ok=True)
    s=(src/"compress.py").read_text().replace("import torch","import numpy as np\nimport torch",1)
    s=s[:s.index("def entropy(t):")]+ENCODER+s[s.index("def restore(data,dtype,shape):"):]
    s=s.replace("bytearray(zlib.decompress(memoryview(data.cpu().numpy())))","field_bytes(data)")
    s=s.replace("bytearray(zlib.decompress(memoryview(buf.numpy())))","field_bytes(buf)")
    (dest/"compress.py").write_text(s)
    shutil.copyfile(src/"assets.pt",dest/"assets.pt")
    return dest
if __name__=="__main__": print(build(sys.argv[1]))
