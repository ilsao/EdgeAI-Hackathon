"""Build v13_exact from the locked v13_r180 encoder and spectrum197 byte codecs.

Run with python3 bench/v13/build_exact.py. No model or PyTorch import is needed.
An identical build is a no-op. A modified output is never overwritten.
"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "highrate" / "submissions"
BASE = SUB / "v13_r180"
CODEC = SUB / "spectrum197"
DEST = SUB / "v13_exact"
LOCK = HERE / "v13_exact.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_locked(folder, lock):
    expected = json.loads(lock.read_bytes())
    source = (folder / "compress.py").read_bytes()
    assets = (folder / "assets.pt").read_bytes()
    if expected != {"compress.py": digest(source), "assets.pt": digest(assets)}:
        raise ValueError(f"Input hashes changed in {folder}")
    return source.decode("utf-8"), assets


def check_assets():
    # Both locked torch.save files use protocol 2. The larger dictionary
    # appends three entries before SETITEMS, STOP. Compare the original
    # descriptors and every underlying storage without unpickling the files.
    with ZipFile(BASE / "assets.pt") as old, ZipFile(CODEC / "assets.pt") as new:
        meta = old.read("assets/data.pkl")
        if not meta.endswith(b"u.") or not new.read("assets/data.pkl").startswith(meta[:-2]):
            raise ValueError("Original tensor descriptors changed")
        for key in old.namelist():
            if key == "assets/byteorder" or key.startswith("assets/data/"):
                if old.read(key) != new.read(key):
                    raise ValueError(f"Changed tensor data in {key}")


REPACK = '''        return self.repack(packet)

    @torch.inference_mode()
    def repack(self, packet):
        """Recode the final v13 packet after both allocation passes and fitting."""
        if len(packet) != 2 or packet[0] == "raw":
            return packet
        payload = unpack_wire(packet[0])
        wire, block = pack_exact(self, payload, packet[1])
        candidate = compact_wire(self, wire, payload), block, "v13_exact"
        return candidate if archive_size(candidate) < archive_size(packet) else packet

'''

DECODE = '''    def inner_packet(self, packet):
        if len(packet) == 3:
            return unpack_exact(self, (packet[0], None))[0]
        return unpack_wire(packet[0])

    @torch.inference_mode()
    def decompress(self, packet):
        if packet[0] == "raw":
            return [
                (k, v, torch.ones(k.shape[:3], dtype=torch.bool, device=k.device))
                for k, v in packet[1]
            ]
        if len(packet) == 3:
            payload, block = unpack_exact(self, packet[:2])
        else:
            payload, block = unpack_wire(packet[0]), packet[1]
        return add_delta(self.recover(payload), block)

'''


def program(base, codec):
    def part(source, start, stop=None):
        left = source.index(start)
        right = source.index(stop, left + len(start)) if stop else None
        return source[left:right]

    def edit(old, new):
        nonlocal base
        if base.count(old) != 1:
            raise ValueError(f"Ambiguous source edit at {old[:60]!r}")
        base = base.replace(old, new)

    edit('"""Qwen3-8B KV codec', '"""v13_exact. Qwen3-8B KV codec')
    edit(
        part(base, "        self.params = {", "        # Eight key groups"),
        part(codec, '        center = asset.pop("center")', "        # Eight key groups"),
    )
    # The decoder can also be constructed without a tokenizer for KV-only checks.
    edit("        vocab = tokenizer.", "        if tokenizer is None:\n            return\n        vocab = tokenizer.")
    edit("        self._ids = ids\n", "")
    edit("self._ids.flatten()", "ids.flatten()")
    edit("self.allocate(kv, *state, peaks, budget, weight, tight)",
         "self.allocate(kv, *state, peaks, budget, weight, tight, ids)")
    edit("stats, budget, weight, tight):", "stats, budget, weight, tight, ids):")
    edit(part(base, "        return packet\n", "    def encode_packet("), REPACK)
    edit(part(base, "    def inner_packet(", "    def finalize("), DECODE)
    edit(part(base, "def unpack_bytes(", "def pack_wire("),
         part(codec, "def unpack_bytes(", "def pack_wire("))
    # Only import the reversible encoding functions, preserving v13's selection,
    # replay, capacity test, optional correction and reconstruction code.
    base = base.rstrip() + "\n\n\n"
    for start, stop in [
        ("def ans_tables(", "def projection("),
        ("def nibble_model(", "def quotes("),
        ("def mask_model(", "def weighted("),
        ("def previous_rows(", None),
    ]:
        base += part(codec, start, stop)
    compile(base, "compress.py", "exec")
    return base.encode("utf-8")


def build():
    base, _ = read_locked(BASE, HERE / "v13_r180.json")
    codec, assets = read_locked(CODEC, HERE.parent / "spectrum197/spectrum197.json")
    check_assets()
    source = program(base, codec)
    if len(source) > 2**20 or len(assets) > 100 * 2**20:
        raise ValueError("Submission exceeds the contest size limit")
    files = {"compress.py": source, "assets.pt": assets}
    hashes = {name: digest(data) for name, data in files.items()}
    if LOCK.exists() and json.loads(LOCK.read_bytes()) != hashes:
        raise FileExistsError(f"Different hashes in {LOCK}")
    if DEST.exists():
        if set(DEST.iterdir()) != {DEST / name for name in files} or any(
            digest((DEST / name).read_bytes()) != value for name, value in hashes.items()
        ):
            raise FileExistsError(f"Different submission in {DEST}")
    else:
        with TemporaryDirectory(dir=SUB) as tmp:
            for name, data in files.items():
                (Path(tmp) / name).write_bytes(data)
            Path(tmp).rename(DEST)
    if not LOCK.exists():
        with LOCK.open("x", encoding="utf-8") as out:
            out.write(json.dumps(hashes, indent=2) + "\n")
    return hashes


if __name__ == "__main__":
    print(build())
