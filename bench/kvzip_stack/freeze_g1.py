"""Freeze the sequential five-stage control before looking at any held-out predictions."""
import hashlib
import json
import sys
from shutil import copyfile

from build import HERE, OUT, build_single_deflate
from freeze import read_job


def main():
    dev = sys.argv[1]
    rows = read_job(dev)
    items = [r["arms"]["g1"]["wires"]["deflate"] for r in rows]
    perf = 100 * sum(x["score"] for x in items) / sum(r["ref_score"] for r in rows)
    assert perf>=95 and max(x["total_s"] for x in items)<60
    build_single_deflate("g1")
    files = {}
    for wire,role in (("deflate","portable"),("deflate_joint","portable_single_deflate"),
                      ("zstd","research_zstd"),("field_zstd","research_field_zstd")):
        dest = OUT/"frozen_g1"/role
        dest.mkdir(exist_ok=True,parents=True)
        files[role] = {}
        for name in ("compress.py","assets.pt"):
            copyfile(OUT/"g1"/wire/name,dest/name)
            files[role][name] = hashlib.sha256((dest/name).read_bytes()).hexdigest()
    record = dict(winner="g1",development_job=dev,perf=perf,files=files,
                  rule="Sequential arm cleared 95% and maximum <60 s on the full development set; confirm alongside frozen G2")
    (HERE/"results/g1-frozen.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__ == "__main__":
    main()
