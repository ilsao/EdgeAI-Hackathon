"""Build portable variants from the unmodified conservative submission and published checkpoint."""
import hashlib
import json
import os
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]/"highrate/submissions/conservative"
OUT = Path(os.environ["KV_WORK"])/"neural_restore"
SHA = "cb634cff1aab0f0dc44ef7eae24833565fdb792b4e69cd8bba7fdbb69dda2c0f"
SOURCE = OUT/"upstream/qwen3-8b_restorekv_plus.pt"

def build():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SHA
    ck = torch.load(SOURCE, weights_only=True, map_location="cpu")
    emb = ck["restore"]["state_dict"]["embeddings"]
    cfg = ck["restore"]["restore_config"]
    assert emb.shape == (8,4096) and (cfg["lora_rank"], cfg["lora_alpha"]) == (8,16)
    state = ck["trainable_model_state"]
    adapters = {k.removesuffix(".lora_a"): (a,state[k.removesuffix(".lora_a")+".lora_b"])
                for k,a in state.items() if k.endswith(".lora_a")}
    assert len(adapters)==36*7 and all(a.size(0)==b.size(1)==8 for a,b in adapters.values())
    for keep in (8,10,12.5,15,17):
        for bits,rb in [(16,0),(16,16),(3,0),(3,16),(3,8),(3,4),(3,3)]:
            path=OUT/"variants"/f"k{keep}-b{bits}-r{rb}"
            path.mkdir(exist_ok=True, parents=True)
            assets=torch.load(BASE/"assets.pt", weights_only=True)
            assets["config"].update(bits=bits, keep=keep/100, restore_bits=rb)
            if rb:
                assets.update(embeddings=emb,adapters=adapters)
            code=(BASE/"compress.py").read_text()+(HERE/"codec.inc").read_text()
            (path/"compress.py").write_text(code)
            torch.save(assets,path/"assets.pt")
            assert (path/"assets.pt").stat().st_size<=100*2**20

if __name__=="__main__": build()
