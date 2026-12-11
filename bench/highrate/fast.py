"""Parallelize independent zlib fields without changing encoded data or restored KV."""
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

import torch

from report import ROOT,DEST,OUT
from paths import VARIANTS


def build():
    src=VARIANTS / "plus3_15"
    dest=VARIANTS / "plus3_fast"
    dest.mkdir(exist_ok=True)
    shutil.copyfile(src/"assets.pt",dest/"assets.pt")
    s=(src/"compress.py").read_text().replace("from contextlib import ExitStack",
        "from concurrent.futures import ThreadPoolExecutor\nfrom contextlib import ExitStack")
    s=s.replace("    def encode(self,kv,mask):","""    def encode(self,kv,mask):
        with ThreadPoolExecutor(max_workers=4) as pool:
            return self.encode_fields(kv,mask,pool)

    def encode_fields(self,kv,mask,pool):""")
    s=s.replace("entropy(torch.cat(col)) if col", "pool.submit(entropy,torch.cat(col).contiguous().cpu()) if col")
    s=s.replace("        return n,counts,blocks","""        return n,counts,[[x if isinstance(x,torch.Tensor) else x.result() for x in layer] for layer in blocks]""")
    s=s.replace("        result=[]\n        for l,(sizes,block)", """        def inflate(buf):
            return bytearray(zlib.decompress(memoryview(buf.numpy())))
        with ThreadPoolExecutor(max_workers=4) as pool:
            fields=[[pool.submit(inflate,buf) if len(buf) else None for buf in layer] for layer in blocks]
            return self.decode_fields(n,counts,fields)

    def decode_fields(self,n,counts,blocks):
        result=[]
        for l,(sizes,block)""")
    s=s.replace("restore(buf,dt,(-1,)) if len(buf) else None", "torch.frombuffer(buf.result(),dtype=dt).cuda() if buf is not None else None")
    assert "pool.submit(entropy" in s and "torch.frombuffer(buf.result()" in s
    (dest/"compress.py").write_text(s)
    cfg={"stage":"holdout","manifest":"confirm-set.json","reference_job":"1013121","arms":["plus3_fast"]}
    (OUT/"final-fast.json").write_text(json.dumps(cfg,indent=2))


@torch.inference_mode()
def check():
    sys.path.insert(0,str(ROOT/"bench"))
    from common import load_model,prefill,tokenizer
    from evaluate import codec
    from screen import article
    tok,model=tokenizer(),load_model()
    result=[]
    for i,length in ((2,4096),(3,16384)):
        ids=tok((article(i)+"\n")*5,return_tensors="pt").input_ids[:,:length].cuda()
        _,kv,q=prefill(model,ids,window=32)
        digest=None; expected=None
        for name in ("plus3_15","plus3_fast"):
            obj=codec(VARIANTS / name/"compress.py",1.,model,tok)
            payload=obj.compress(kv,q,{"input_ids":ids,"context_length":length})
            f=io.BytesIO();torch.save(payload,f)
            h=hashlib.sha256(f.getbuffer()).hexdigest()
            restored=obj.decompress(payload)
            if expected is None:
                expected=restored;digest=h
            else:
                assert h==digest
                assert all(torch.equal(a,b) for x,y in zip(expected,restored,strict=True) for a,b in zip(x,y,strict=True))
            del obj,payload,restored,f
        result.append(dict(length=length,canonical_archive_sha256=digest,equal=True))
        del expected,kv,q
    (DEST/"fast-equivalence.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    if sys.argv[1]=="build":build()
    else:check()
