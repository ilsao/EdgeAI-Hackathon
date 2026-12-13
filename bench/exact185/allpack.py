"""Test every development packet through the standalone submission's reversible byte codec."""

import json
import sys

import torch
from edgefit import HERE, f, folder
from exactpack import DEST, digest
from roundtrip185 import equal, paths, report, size
from shared185 import predecessor


@torch.inference_mode()
def check():
    torch.set_num_threads(4)
    lock = json.loads((HERE / "exact185.json").read_bytes())
    assert all(digest(DEST / k) == v for k, v in lock.items())
    obj = f.codec(DEST / "compress.py", 1, None, None)
    old = predecessor(None, None)
    glob = obj.inner_packet.__globals__
    output = []
    for row in paths(999):
        original = row["packet"]
        inner = old.inner_packet(original)
        t = f.seconds()
        data = glob["pack_exact"](obj, inner, original[1])
        enc = f.seconds() - t
        t = f.seconds()
        result = glob["unpack_exact"](obj, data)
        dec = f.seconds() - t
        assert equal(result, (inner, original[1]))
        b = size(data)
        print(row["tag"], row["n"], round(row["n"] * 147456 / b, 2), flush=True)
        output.append(
            {
                "tag": row["tag"],
                "n": row["n"],
                "bytes": b,
                "before": size(original),
                "enc": enc,
                "dec": dec,
                "equal": True,
            }
        )
    (folder() / f"all{f.shard}.json").write_text(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1], "all")
    else:
        check()
