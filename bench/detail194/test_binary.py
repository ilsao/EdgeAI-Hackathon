import json
from pathlib import Path

import splits
import torch
from binary import decode_bitmap, encode_bitmap
from fd import codec, f, items, predecessor, scores_row, size


@torch.inference_mode()
def main():
    splits.configure("dev")
    splits.prepare("dev")
    obj = codec(None, None)
    old = predecessor(None, None)
    g = obj.finalize.__globals__
    rows = []
    for tag, i, ids in list(items("delay", 4)) + list(items("direct", 4)):
        row = scores_row(tag, i, ids)
        data = old.inner_packet(row["packet"])
        fields = data[0][0][0]
        counts, mask = fields[0], fields[3]
        n = ids.numel()
        before = size(g["mask_encode"](counts, n, mask))
        case = {"tag": tag, "n": n, "old": before}
        for order in (1, -1):
            start = f.seconds()
            p = encode_bitmap(counts, n, mask, 1024, order)
            t = f.seconds()
            decoded = decode_bitmap(counts, n, p)
            end = f.seconds()
            assert torch.equal(decoded, mask)
            case[str(order)] = [size(p), round(t - start, 3), round(end - t, 3)]
        print(case)
        rows.append(case)
    (Path(__file__).parent / "results/binary.json").write_text(
        json.dumps({"job": f.job, "cases": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
