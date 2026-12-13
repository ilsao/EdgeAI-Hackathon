"""Generate a standalone two-file submission from the frozen sentry192 sources."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "highrate/submissions"
BASE = SUB / "sentry192"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(name, rows, percent, plain, adaptive):
    check = json.loads((HERE.parent / "sentry192/sentry192.json").read_bytes())
    assert all(sha(BASE / k) == value for k, value in check.items())
    code = (BASE / "compress.py").read_text()
    if not plain:
        from unknown import transform

        code = transform(code)
        assert "    pq_percent = 70" in code
        code = code.replace("    pq_percent = 70", f"    pq_percent = {percent}")

    def edit(start, stop, repl):
        nonlocal code
        a = code.index(start)
        b = code.index(stop, a + len(start))
        code = code[:a] + repl + code[b:]

    edit(
        '"""Qwen3',
        "import io",
        '''"""Qwen3-8B. Joint selection of KV precision and eviction.

Full prompts allocate 0, 2, 4 or 8 bits using estimated attention error.
Unknown queries use the calibrated shared projection and sparse residuals.
Only the encoder runs the model. Both branches are self-contained on disk.
"""

''',
    )
    edit(
        "    reserve = 16",
        "    smooth",
        f"""    sparse_bits = 0
    sparse_rows = {rows}
    reserve = 16
""",
    )
    if adaptive:
        from adaptive import adapt

        assert not plain
        code = adapt(code)
    else:
        edit(
            "        peaks, obs, full, tokens",
            "        state = self.prepare",
            """        peaks, obs, full, _ = measure(self, kv, ids, direct)
        if direct:
            return sparse_encode(self, kv, full, n)
        probes = future_queries(self, kv, ids)
        peaks = peaks * weight + sample_queries(kv, probes) * (1 - weight)
""",
        )
        edit(
            "            if not direct:",
            "            wire = pack_exact",
            """            codes = normalized(self, payload[0][0][1])
            dz = directions(self, kv, self.recover(payload), state[0])
            payload = replace(payload, lloyd(codes + 0.35 * dz))
""",
        )
        code = code.replace("(1900 if direct else 1854)", "1854")
        edit(
            "        if direct:\n            if room",
            "            restored = self.recover(payload)\n            cov",
            """        if room > 2560:
""",
        )
        edit(
            "        layers = self.recover(self.inner_packet(packet))",
            "    def finalize",
            """        if packet[2]:
            return sparse_decode(packet[0])
        layers = self.recover(self.inner_packet(packet))
        return apply(layers, packet[1], 1.0) if packet[1] is not None else layers

""",
        )
        edit("def pack_wire(", "def ans_tables(", "")
        code = code.replace(
            "range(96 if extend else obj.steps)", "range(64 if extend else obj.steps)"
        )
        code = code.rstrip() + "\n\n\n" + (HERE / "joint.inc").read_text()
    compile(code, "compress.py", "exec")
    dst = SUB / name
    dst.mkdir(exist_ok=False)
    (dst / "compress.py").write_text(code)
    if name.endswith("_dev"):
        (dst / "assets.pt").symlink_to("../sentry192/assets.pt")
    else:
        shutil.copyfile(BASE / "assets.pt", dst / "assets.pt")
        digest = {k: sha(dst / k) for k in check}
        (HERE / (name + ".json")).write_text(json.dumps(digest, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--rows", type=int, default=48)
    p.add_argument("--percent", type=int, default=70)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--adaptive", action="store_true")
    make(**vars(p.parse_args()))
