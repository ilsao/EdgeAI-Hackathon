"""Generic text calibration for a reversible edge predictor. No evaluation examples."""

import sys
from pathlib import Path

import torch
from shared185 import common_model, f, predecessor
from training import examples

HERE = Path(__file__).resolve().parent
BASE = f.WORK / "exact185"


def folder(job=None):
    d = BASE / (job or f.job)
    d.mkdir(exist_ok=True, parents=True)
    return d


def orient(edge, scale, n, rotary):
    v = edge.float() * scale.float()
    pos = torch.tensor([0, 1, 2, 3, n - 4, n - 3, n - 2, n - 1], device=v.device)
    v[:, 0] = rotary(v[:, 0], pos, True)
    return v


@torch.inference_mode()
def train(count):
    model, tok = common_model()
    obj = predecessor(model, tok)
    rotary = obj.quantize.__globals__["rotary"]
    rows = []
    for idx, (text, suffix) in enumerate(examples(tok, f.shard, count, seed=938812)):
        ids = torch.tensor([text + suffix[(idx + f.shard) % 5]], device="cuda")
        _, kv, q = f.prefill(model, ids, 32)
        packet = obj.compress(kv, q, {"input_ids": ids, "context_length": ids.numel()})
        data = obj.inner_packet(packet)
        fields = data[0][0][0]
        edge, s = fields[1:3]
        rows.append(orient(edge, s, ids.numel(), rotary).half())
        print("calibration", idx, ids.numel(), flush=True)
        del kv, q, packet, data
    torch.save(torch.stack(rows), folder() / f"edge{f.shard}.pt")


def fit(job):
    rows = torch.cat(
        [torch.load(folder(job) / f"edge{i}.pt", weights_only=True) for i in range(16)]
    )
    predictor = rows.float().median(0).values.half()
    assert torch.isfinite(predictor).all()
    torch.save(predictor, folder(job) / "predictor.pt")
    print("Calibration samples", len(rows), "bytes", predictor.nbytes)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(sys.argv[2])
    else:
        train(int(sys.argv[1]))
