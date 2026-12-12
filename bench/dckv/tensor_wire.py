"""Package trained parameters for tensor-backed byte streams without fitting new weights."""
import os
import shutil
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ["KV_WORK"])/"dckv_pilot"
for history in sorted(OUT.glob("*/training.json")):
    for src in history.parent.glob("*/assets.pt"):
        dst=OUT/"tensor"/src.relative_to(OUT)
        dst.parent.mkdir(parents=True,exist_ok=True)
        state=torch.load(src,weights_only=True)
        state["tensor_wire"]=True
        torch.save(state,dst)
        shutil.copyfile(HERE/"compress.py",dst.with_name("compress.py"))
