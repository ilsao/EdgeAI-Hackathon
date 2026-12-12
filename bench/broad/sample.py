"""Sample calibration activations uniformly on generated documents, excluding boundaries."""

import os
import sys
from pathlib import Path

import torch

here = Path(__file__).parent.resolve()
sys.path.insert(0, str(here.parent / "distill"))
sys.path.insert(0, str(here.parent / "latent"))
import proxy as p
from articles import prepare
from pair import rotary


@torch.inference_mode()
def run():
    prepare(p)
    model = p.load_model()
    out = p.WORK / "broad" / os.environ["SLURM_ARRAY_JOB_ID"]
    out.mkdir(exist_ok=True, parents=True)
    states = []
    for i in p.examples:
        ids = torch.load(p.tmp / f"prefix{i}", weights_only=True)[None].cuda()
        n = ids.size(1)
        _, cache, q = p.prefill(model, ids, 32)
        pos = torch.linspace(8, n - 9, 1536, device="cuda").long()
        features = []
        for k, v in cache:
            raw = rotary(k[0, :, pos], pos, True)
            features.append(torch.cat((raw, v[0, :, pos].float())).half())
        states.append(torch.stack(features))
        del cache, q, features, k, v
        print("collected", i, n)
    torch.save(torch.cat(states, 2).cpu(), out / f"{p.idx}.pt")


if __name__ == "__main__":
    run()
