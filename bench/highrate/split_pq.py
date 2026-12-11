"""Evaluate separate K/V codebook resolutions at wider retention budgets."""
import hashlib
import json
import shutil
import sys

import torch

from report import DEST, OUT, load, summary
from paths import VARIANTS


def save(path, obj):
    path.write_text(json.dumps(obj,indent=2))


# Reversed codebook resolutions at 20% isolate the effect of assigning bits to K vs V.
CONFIGS = {
    "split20": (.20,8,4), "split24": (.24,8,4), "split30": (.30,8,4),
    "reverse20": (.20,4,8), "pluspq_235": (.235,4,4),
}


def build():
    base=VARIANTS / "pluspq_130"
    code=(base/"compress.py").read_text()
    paired_code=code.replace('d=self.cfg["group"]','d=self.cfg["key_group"] if j==0 else self.cfg["value_group"]')
    assert paired_code.count('self.cfg["key_group"]')==2
    paired_code=paired_code.replace('self.params["book"][l,h]','self.params["keybook" if h<8 else "valbook"][l,h%8]')
    books={4:torch.load(base/"assets.pt",weights_only=True)["book"],
           8:torch.load(VARIANTS / "pq8_350" / "assets.pt",weights_only=True)["book"]}
    for arm,(keep,k,v) in CONFIGS.items():
        folder=VARIANTS / arm
        folder.mkdir(exist_ok=True)
        assets=torch.load(base/"assets.pt",weights_only=True)
        if k!=v:
            del assets["book"]
            assets.update(keybook=books[k][:,:8].contiguous(),valbook=books[v][:,8:].contiguous())
        assets["config"].update(keep=keep,key_group=k,value_group=v)
        torch.save(assets,folder/"assets.pt")
        assert (folder/"assets.pt").stat().st_size<=100*2**20
        (folder/"compress.py").write_text(paired_code if k!=v else code)
    cfg={"stage":"dev","arms":list(CONFIGS)}
    save(OUT/"split.json",cfg)
    save(DEST/"split-config.json",cfg)
    save(DEST/"split-selection.json",{"new_arms":CONFIGS,"new_choice":"highest rate among dev Performance >=98, max <60; else highest performance",
         "control_choice":"highest rate previously passing 95 on both holdouts; else highest minimum performance among the seven shared arms",
         "new_evaluation":"third, untouched holdout; freeze two packages before opening it", "seed":593821})


def freeze(job):
    rows=load(job)
    stats={name:summary(rows,name) for name in CONFIGS}
    stable=[n for n,d in stats.items() if d["perf"]>=98 and d["worst"]<60]
    new=max(stable,key=lambda n:stats[n]["ratio"]) if stable else max(stats,key=lambda n:stats[n]["perf"])
    first=json.loads((DEST/"holdout.json").read_text())
    second=json.loads((DEST/"confirmation.json").read_text())
    both=first.keys() & second.keys()
    passing=[n for n in both if min(first[n]["perf"],second[n]["perf"])>=95 and max(first[n]["worst"],second[n]["worst"])<60]
    control=max(passing,key=lambda n:min(first[n]["ratio"],second[n]["ratio"])) if passing else max(both,key=lambda n:min(first[n]["perf"],second[n]["perf"]))
    # The conservative operating point is also independently confirmed.
    arms=list(dict.fromkeys([control,new,"plus3_15","plus3_fast"]))
    cfg={"stage":"holdout","manifest":"audit-set.json","arms":arms,"new":new,"control":control}
    save(OUT/"final-split.json",cfg);save(DEST/"split-frozen.json",cfg)
    # Test the frozen method against all three independent uncompressed denominators.
    b={"stage":"holdout","manifest":"confirm-set.json","reference_job":"1013121","arms":["plus3_fast",new]}
    a={"stage":"holdout","reference_job":"1013034","arms":[new]}
    save(OUT/"final-fast.json",b)
    save(OUT/"final-split-A.json",a)
    save(DEST/"split-transfer.json",{"A":a,"B":b})
    print(cfg)


if __name__=="__main__":
    if sys.argv[1]=="build":build()
    else:freeze(sys.argv[2])
