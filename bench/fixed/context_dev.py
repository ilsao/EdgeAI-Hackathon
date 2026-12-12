"""Check a reduced-rank residual model against the frozen reference on dev only."""

import json
import sys

import torch
from channels import p as probe
from contextual import contextual, mask_of
from splits import configure, f, prepare


@torch.inference_mode()
def decode(training):
    model = f.load_model()
    obj = f.codec(f.submission / "compress.py", 1, None, None)
    folder = f.store / training
    obj.params.update(
        {
            k: v.cuda()
            for k, v in torch.load(folder / "regression.pt", weights_only=True).items()
        }
    )
    result = []
    for index, r in enumerate(f.batch()):
        packet = torch.load(f.tmp / f"packet{index}", weights_only=True)
        ref = obj.decompress(packet)
        mask = mask_of(packet)
        approx = {"origin": ref}
        for multiplier in (0.5, 1.0, 1.4):
            extra = [(k.clone(), v.clone(), m) for k, v, m in ref]
            approx[str(multiplier)] = contextual(
                extra, packet[1], mask, obj.params, multiplier
            )
        del packet, extra
        prefix = torch.load(f.tmp / "prefixes", weights_only=True)[index][None].cuda()
        suffix, limit = torch.load(f.tmp / f"suffix{index}", weights_only=True)
        n = r["cut"]
        request = suffix.tolist()
        _, full, _ = f.prefill(model, prefix, 32)
        answer = probe.respond(model, full, n, request, min(32, limit))
        target = probe.logits(model, full, n, request, answer)
        measures = {}
        for key, seq in approx.items():
            lp = probe.logits(model, seq, n, request, answer)
            per = (target.exp() * (target - lp)).sum(-1)
            tv = (target.exp() - lp.exp()).abs().sum(-1) * 0.5
            measures[key] = [
                per.mean().item(),
                per[:4].mean().item(),
                tv.mean().item(),
                (lp.argmax(-1) == target.argmax(-1)).float().mean().item(),
            ]
        result.append(measures)
        del approx, ref, seq, full
        print("decoded", index)
    dest = f.store / f.job
    dest.mkdir(exist_ok=True, parents=True)
    (dest / f"{f.shard}.json").write_text(json.dumps(result))


if __name__ == "__main__":
    phase, training, parent = sys.argv[1:4]
    configure("dev")
    f.submission = f.ROOT / "highrate/submissions" / parent
    if phase == "prepare":
        prepare("dev")
    elif phase == "encode":
        f.compute(True)
    elif phase == "decode":
        decode(training)
