"""Check a per-head K,V channel mixer against the frozen reference on dev only."""

import json
import sys

import torch
from channels import channel_parts, mask_of
from channels import p as probe
from cross import cross_adjust
from splits import configure, f, prepare


@torch.inference_mode()
def decode(training):
    model = f.load_model()
    obj = f.codec(f.submission / "compress.py", 1, None, None)
    folder = f.store / training
    obj.params.update(
        {
            k: v.cuda()
            for k, v in torch.load(folder / "cross.pt", weights_only=True).items()
        }
    )
    result = []
    for index, r in enumerate(f.batch()):
        packet = torch.load(f.tmp / f"packet{index}", weights_only=True)
        ref = obj.decompress(packet)
        features = list(channel_parts(ref, mask_of(packet)))
        approx = {"origin": ref}
        for multiplier in (0.6, 1.2, 2.0):
            approx[str(multiplier)] = cross_adjust(
                features,
                ref,
                obj.params["cross_left"] * multiplier,
                obj.params["cross_right"],
            )
        del packet, features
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
