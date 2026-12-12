"""Integrity checks for the delayed-query RULER holdout."""

import hashlib
import os
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
STORE = Path(os.environ["KV_WORK"]) / "ruler"
SUBMISSION = HERE.parents[1] / "highrate/submissions/final"
REV = "24adceac8a0e6532936e8d721cd9e9084d2e4686"
SOURCE = {
    4096: "47951890333763a6eede43bc5dbdc9f4f028f312a312f7299db05f7485ad1444",
    8192: "bc1a86a21e7e91aea9c0615bd2a9704661d77147efab14faf39945cb758d04fc",
    16384: "061d1090d4fde891fa8c1fb66253c33ae50f8e68fe473a70bd162e463c240000",
}
LOCK = {
    "compress.py": "4260a38274646e18ac88ab0bb902d42163a1d86a4538429b60e1571029544210",
    "assets.pt": "aa911808b0b4f6dcd5b063cf8128b92fd802c26681f5f57a668cae1ec440d33c",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_codec():
    for name, digest in LOCK.items():
        assert sha((SUBMISSION / name).read_bytes()) == digest


def parquet(bucket):
    path = STORE / REV / f"{bucket}.parquet"
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SOURCE[bucket]
    return path


def pack(ids):
    return struct.pack(f"<{len(ids)}I", *ids)
