import json
from pathlib import Path

import splits
import torch
from boundary import edge_decode, edge_encode, edge_laws
from fd import f, items, predecessor, scores_row, size


@torch.inference_mode()
def main():
    splits.configure("dev")
    splits.prepare("dev")
    obj = f.codec(f.ROOT / "highrate/submissions/sentry192/compress.py", 1, None, None)
    old = predecessor(None, None)
    g = obj.finalize.__globals__
    rows = []
    for tag, i, ids in list(items("delay", 4)) + list(items("direct", 4)):
        row = scores_row(tag, i, ids)
        data = old.inner_packet(row["packet"])
        fields = data[0][0][0]
        n = ids.numel()
        raw, step = fields[1:3]
        chunks = g["boundary_pack"](
            raw, obj.params["center"], obj.params["predictor"], n, step
        )
        pred = g["boundary_prediction"](obj.params["predictor"], n, step)
        before = size(chunks)
        start = f.seconds()
        packed = edge_encode(raw, pred, edge_laws())
        t = f.seconds()
        y = edge_decode(packed, pred, edge_laws(), g["ans_tables"])
        end = f.seconds()
        assert torch.equal(raw[:, :, :, 3:], y)
        after = size((chunks[0], chunks[3], packed))
        case = {
            "tag": tag,
            "n": n,
            "old": before,
            "new": after,
            "saved": before - after,
            "encode": round(t - start, 3),
            "decode": round(end - t, 3),
        }
        print(case)
        rows.append(case)
    (Path(__file__).parent / "results/boundary.json").write_text(
        json.dumps({"job": f.job, "cases": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
