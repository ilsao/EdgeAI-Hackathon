"""Generate the delayed-query v13_joint variant with only the Python standard library."""
import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "highrate/submissions"
BASE = SUB / "v13_exact"
DEST = SUB / "v13_joint"
LOCK = HERE / "v13_joint.json"
ALLOCATOR = HERE.parent / "tradeoff/unknown.py"
ALLOCATOR_SHA = "6bb088dea3835c5c2b4bfc8bfc0d3c7f5eb8c68169da0eaa7c4d89f712dc3974"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def methods():
    # Copy only the source template. Its original transform assumes sentry192.
    data = ALLOCATOR.read_bytes()
    if digest(data) != ALLOCATOR_SHA:
        raise ValueError("Unexpected allocator source")
    assignment, = [
        node for node in ast.parse(data).body
        if isinstance(node, ast.Assign) and node.targets[0].id == "_METHODS"
    ]
    code = ast.literal_eval(assignment.value)
    edits = [
        ("pq_percent = 70", "pq_percent = 93"),
        # Keep at least the original reference width for normalizing replay
        # scores. Bound the expensive per-candidate distortion calculations.
        ("topk(3 * reference)", "topk(max(reference, min(10000, 3 * reference)))"),
        ("        x[:, 2] = rotary", """        x[:, 0] = rotary(x[:, 0], pos, True)
        fill = (0.1 * self.fill, self.vfill)
        x[:, 2] = rotary"""),
        # PQ encodes the residual against the full prediction. The zero-byte
        # alternative uses only 70% of that prediction for K, 100% for V.
        ("                base = raw.square().sum(1).clamp_min(1e-8)", """                # Estimate the shared prediction from the original and BF16 residual.
                shared = x[sl, j] - x[sl, j + 2]
                omitted = r + (1.0 - fill[j]) * shared
                base = (omitted[:, None] @ basis).squeeze(1).square().sum(1).clamp_min(1e-8)"""),
        ("gain = (96 * gain).round()", "gain = (96 * gain.pow(self.gain[j])).round()"),
    ]
    for old, new in edits:
        if code.count(old) != 1:
            raise ValueError(f"Missing edit in trial pricing: {old}")
        code = code.replace(old, new)
    return code


def program(raw):
    # Preserve the complete-prompt branch's arithmetic and order of operations.
    start = raw.index("    def allocate(")
    end = raw.index("    @torch.inference_mode()", start)
    section = raw[start:end]
    i = section.index("        count = max(")
    j = section.index("        # Favor positions")
    k = section.index("        rank.view(-1)[picked]")
    if section.count("rank = rank * boost") != 1:
        raise ValueError("Expected the v13 vocabulary boost")
    fixed = """        offset_cost = 36 * 8 * (128 + 2) + 1024
        available = (
            limit - 136 * n - 288 * 2080 - (36 - self.reclaimed) * n
            - 8192 - offset_cost
        )
        if weight >= 0.5:
            count = max(1, int(n * budget / 148))
            picked, extra = self.detail(kv, stats * boost, count)
            rows = (available - 148 * count) // 15
"""
    joint = """        if weight < 0.5:
            priority, count, rows = self.trade_rows(
                kv, residual, rank, stats * boost, budget, available
            )
            picked, extra = self.detail(kv, priority, count)
"""
    updated = section[:i] + fixed + section[j:k] + joint + section[k:]
    result = raw[:start] + methods() + updated + raw[end:]
    result = result.replace('"""v13_exact.', '"""v13_joint.', 1)
    compile(result, "compress.py", "exec")
    return result.encode("utf-8")


def build():
    files = {name: (BASE / name).read_bytes() for name in ("compress.py", "assets.pt")}
    hashes = {name: digest(data) for name, data in files.items()}
    if hashes != json.loads((HERE / "v13_exact.json").read_bytes()):
        raise ValueError("Unrecognized v13_exact input")
    files["compress.py"] = program(files["compress.py"].decode("utf-8"))
    if len(files["compress.py"]) > 2**20 or len(files["assets.pt"]) > 100 * 2**20:
        raise ValueError("Submission too large")
    hashes["compress.py"] = digest(files["compress.py"])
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
