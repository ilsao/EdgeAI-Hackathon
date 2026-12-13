"""Byte-for-byte comparison of all fields, including original PQ and mask streams."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import splits
import torch
from differential import differential
from fd import f, items, predecessor, scores_row, size
from multiref import multi

HERE = Path(__file__).resolve().parent


def same(a, b, path=()):
    if isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            same(x, y, (*path, i))
    elif isinstance(a, torch.Tensor):
        assert a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b), (
            path,
            a.shape,
            b.shape,
        )
    else:
        assert a == b


@torch.inference_mode()
def main():
    splits.configure("dev")
    splits.prepare("dev")
    src = f.ROOT / "highrate/submissions/key196/compress.py"
    obj = f.codec(src, 1, None, None)
    old = predecessor(None, None)
    g = obj.finalize.__globals__
    # Research driver only. The portable file is assembled offline by make.py.
    with TemporaryDirectory() as d:
        path = Path(d) / "compress.py"
        path.write_text(differential(multi(src.read_text())))
        path.with_name("assets.pt").symlink_to(src.with_name("assets.pt"))
        module = f.codec(path, 1, None, None)
        test = module.finalize.__globals__
    results = []
    for j, (tag, i, ids) in enumerate(
        list(items("delay", 4)) + list(items("direct", 4))
    ):
        row = scores_row(tag, i, ids)
        data = old.inner_packet(row["packet"])
        wire = g["pack_exact"](obj, data, None)[0]
        original = g["compact_wire"](obj, wire, data)
        before = size(original)
        begin = f.seconds()
        packed = test["compact_wire"](obj, wire, data)
        stop = f.seconds()
        buf = io.BytesIO()
        torch.save(packed, buf)
        after = buf.tell()
        buf.seek(0)
        clone = torch.load(buf, weights_only=True)
        assert after * 1851 <= ids.numel() * 1474560
        z = f.seconds()
        actual = test["unpack_exact"](obj, (clone, None))[0]
        end = f.seconds()
        same(clone, packed)
        same(data, actual)
        custom = test["latent_encode"](data[0][0][1][0])
        same(test["latent_decode"](custom, (-1, 128)), data[0][0][1][0])
        if j == 0:
            # Exercise the raw fallback, as well as the base allocation packet.
            plain = list(wire)
            plain[3] = data[0][0][0][4:7]
            assert len(plain[3]) == 3
            cold = test["compact_wire"](obj, plain, data)
            same(data, test["unpack_exact"](obj, (cold, None))[0])
            same(data, test["unpack_exact"](obj, (wire, None))[0])
        d = {
            "tag": tag,
            "n": ids.numel(),
            "before": before,
            "after": after,
            "differential": len(packed[6]) == 5,
            "saved": before - after,
            "copy": len(packed[-1]) == 3 and isinstance(packed[-1][2], torch.Tensor),
            "encode": stop - begin,
            "decode": end - z,
        }
        results.append(d)
        print(d)
    assert sum(r["saved"] for r in results) > 0
    print("saved", sum(r["saved"] for r in results))
    (HERE / "results/latent.json").write_text(
        json.dumps({"job": f.job, "cases": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
