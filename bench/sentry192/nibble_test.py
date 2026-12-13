import json
from pathlib import Path

import splits
import torch
from compact import nibble_decode, nibble_encode
from fd import codec, f, items, predecessor, scores_row, size


@torch.inference_mode()
def run():
    splits.configure("dev")
    splits.prepare("dev")
    obj = codec(None, None)
    old = predecessor(None, None)
    g = obj.finalize.__globals__
    out = []
    for tag, i, ids in list(items("delay", 4)) + list(items("direct", 4)):
        row = scores_row(tag, i, ids)
        payload = old.inner_packet(row["packet"])
        orig = g["pack_exact"](obj, payload, None)[0]
        sizes = [size(orig)]
        t = f.seconds()
        for loc, z in [(6, payload[0][0][1][0]), (8, payload[0][1][1])]:
            assert z.numel() == len(z) * 128 and len(z) < 32768
            b = nibble_encode(z)
            restored = nibble_decode(b, z.shape)
            assert torch.equal(z, restored)
            sizes.append(size(orig[loc]) - size(b))
        out.append([tag, i, ids.numel(), *sizes, round(f.seconds() - t, 3)])
        print(out[-1])
    (Path(__file__).parent / "results/nibble.json").write_text(
        json.dumps({"job": f.job, "timing": out}, indent=1) + "\n"
    )


if __name__ == "__main__":
    run()
