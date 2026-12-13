"""Create development variants of the audited v13_exact codec."""
import hashlib
import json
from pathlib import Path
import shutil
HERE=Path(__file__).resolve().parent
SUB=HERE.parents[1]/"highrate/submissions"
SOURCE=SUB/"v13_exact"
def swap(code,a,b):
    assert code.count(a)==1, a
    return code.replace(a,b)
def base():
    code=(SOURCE/"compress.py").read_text()
    assert hashlib.sha256(code.encode()).hexdigest()==json.loads((HERE.parent/"v13/v13_exact.json").read_text())["compress.py"]
    code=swap(code,'"""v13_exact.', '"""Rate-constrained shared sketch.')
    code=swap(code,'    reserve = 96','''    reserve = 24
    residual_budget = 239
    overhead = 500000
    price = 15
    power = 0.35
    head_power = 0.5
    broad_mix = 0.
    fit_cap = 0''')
    code=swap(code,'count = capacity(wire, n)','count = min(self.fit_cap, capacity(wire, n))')
    code=swap(code,'budget = self.reserve + (96 - self.reserve) * weight','budget = self.reserve')
    code=swap(code,'        rank = self.select(scores, 0.5 + 0.1 * weight)','''        rows = max(1, int((self.residual_budget*n-self.overhead-138*count)/self.price))
        rank = self.select(scores, self.head_power + 0.1 * weight)
        if self.broad_mix:
            avg = lambda x: x[:, :, 4:-4].mean(-1, True).clamp_min(1e-9)
            broad = stats * (avg(rank) / avg(stats))
            rank = rank.clamp_min(1.e-10).pow(1-self.broad_mix)*broad.clamp_min(1.e-10).pow(self.broad_mix)''')
    code=swap(code,'.pow(0.35 + 0.65 * weight)', '.pow(self.power + 0.65 * weight)')
    code=swap(code,'''        peaks, observations, full, tokens = measure(
            self, kv, ids, True and weight >= 0.5
        )''','''        if weight:
            peaks, observations, full, tokens = measure(self, kv, ids, weight >= 0.5)
        else:
            peaks, observations = 0., None''')
    return code

def materialize(name,code,asset=SOURCE/"assets.pt"):
    assert name.startswith("asp_") and name.isidentifier()
    compile(code,"compress.py","exec")
    dst=SUB/name
    dst.mkdir(exist_ok=True)
    (dst/"compress.py").write_text(code)
    if not (dst/"assets.pt").exists():
        shutil.copyfile(asset,dst/"assets.pt")
    assert hashlib.sha256(asset.read_bytes()).digest()==hashlib.sha256((dst/"assets.pt").read_bytes()).digest()
    assert asset.stat().st_size<=100*2**20 and len(code.encode())<=2**20
    print(name,hashlib.sha256(code.encode()).hexdigest())
if __name__=="__main__":
    materialize("asp_base",base())
