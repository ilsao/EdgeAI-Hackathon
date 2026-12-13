"""Build deterministic timing variants. Only change optional probes at the encoder."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "highrate/submissions/fusion200"
MODES = ("reference", "batch", "cap48")


def lookup(mode):
    return {"batch": 96, "cap48": 48, "reference": 96}[mode]


def apply_speed(raw, mode):
    if mode == "reference":
        return raw
    assert mode in MODES

    def once(a, b):
        nonlocal raw
        assert raw.count(a) == 1
        raw = raw.replace(a, b)

    once(
        "range(96 if extend else obj.steps)",
        f"range({lookup(mode)} if extend else obj.steps)",
    )
    once(
        "def replay_prefix(model, layers, tokens, labels, budget):",
        """def replay_prefix(model, layers, tokens, labels, budget):
    # Use one causal teacher-forced pass for long forecasts only.
    # The first disagreement ends the prefix. BF16 kernels may disagree with
    # sequential argmax for near ties. Verify short answers sequentially.
    if tokens.size(1) >= 48 and budget >= 8:
        width = min(len(labels), budget)
        y = local_logits(model, layers, tokens[:, :width])
        target = tokens.new_tensor(labels[:width])
        wrong = y.argmax(1) != target
        return int(torch.where(wrong.any(), wrong.int().argmax(), width))
""",
    )
    return raw


def build(where):
    ref = json.loads((HERE.parent / "fusion200/fusion200.json").read_bytes())
    assert all(
        hashlib.sha256((BASE / n).read_bytes()).hexdigest() == h for n, h in ref.items()
    )
    raw = (BASE / "compress.py").read_text()
    for name in MODES:
        dst = where / name
        dst.mkdir(parents=True, exist_ok=True)
        file = dst / "compress.py"
        src = apply_speed(raw, name)
        if not file.exists():
            file.write_text(src)
            (dst / "assets.pt").symlink_to(BASE / "assets.pt")
        assert file.read_text() == src
        assert (dst / "assets.pt").resolve() == BASE / "assets.pt"
