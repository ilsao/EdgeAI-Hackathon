"""Build a standalone research compressor from the exact submitted baseline."""

import hashlib
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "highrate/submissions/final"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create(dest):
    locked = json.loads((HERE.parent / "fixed/results/final.json").read_text())[
        "sha256"
    ]
    assert all(digest(BASE / name) == value for name, value in locked.items())
    code = (BASE / "compress.py").read_text()
    code = code.replace(
        "def compress(self, kv, queries, info):",
        "def encode_packet(self, kv, queries, info):",
    )
    code = code.replace(
        "def decompress(self, compressed):", "def decode_packet(self, compressed):"
    )
    before = code.index("            return channels(")
    after = code.index("    def pack(", before)
    code = (
        code[:before]
        + """            return adjusted, mask
        raise ValueError("Missing decoder calibration")

"""
        + (HERE / "methods.inc").read_text()
        + "\n"
        + code[after:]
    )
    code = code.replace(
        "        self.model, self.tok = model, tokenizer",
        """        self.model, self.tok = model, tokenizer
        marker = "<|im_end|>\\n<|im_start|>assistant"
        self.reply_prefix = tokenizer.encode(marker, add_special_tokens=False) if tokenizer is not None else []""",
    )
    compile(code, "compress.py", "exec")
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "compress.py"
    frozen = HERE / "results/lock.json"
    if frozen.exists():
        assert (
            json.loads(frozen.read_text())["compress.py"]
            == hashlib.sha256(code.encode()).hexdigest()
        )
    path.write_text(code)
    shutil.copyfile(BASE / "assets.pt", dest / "assets.pt")
    hashes = {n: digest(dest / n) for n in locked}
    assert hashes["assets.pt"] == locked["assets.pt"] and path.stat().st_size <= 2**20
    frozen.write_text(json.dumps(hashes, indent=2) + "\n")
    print(hashes)


if __name__ == "__main__":
    create(Path(os.environ["KV_WORK"]) / "mixed/candidate")
