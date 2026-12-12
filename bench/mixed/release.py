"""Export only the fixed tail candidate and leave final/ untouched."""

import ast
import json
import shutil

from build import BASE, HERE, digest


def main():
    source = BASE / "compress.py"
    lock = json.loads((HERE.parent / "fixed/results/final.json").read_text())["sha256"]
    assert all(digest(BASE / k) == v for k, v in lock.items())
    output = BASE.parent / "mixed_tail"
    output.mkdir(parents=True, exist_ok=True)
    text = source.read_text()
    text = text.replace(
        "self.model, self.tok = model, tokenizer",
        """self.model, self.tok = model, tokenizer
        marker = "<|im_end|>\\n<|im_start|>assistant"
        self.reply_prefix = tokenizer.encode(marker, add_special_tokens=False) if tokenizer is not None else []""",
    )
    extra = (HERE / "methods.inc").read_text()
    tail = extra[extra.index("    def tail(") : extra.index("    def finish(")]
    finish = extra[
        extra.index("        if tail is not None:") : extra.index(
            "    def last_logits("
        )
    ]
    orig = """        return (counts, edge, step, mask, kc, vc, 16 * shrink(kg) + shrink(vg)), side"""
    assert text.count(orig) == 1
    text = text.replace(
        orig,
        """        packet = (counts, edge, step, mask, kc, vc, 16 * shrink(kg) + shrink(vg)), side
        return packet, self.tail(kv, info["input_ids"]), 1.0

    # The optional tail is serialized per request. The decoder reads no token IDs.
"""
        + tail,
    )
    text = text.replace(
        "    def decompress(self, compressed):",
        "    def decompress(self, payload):\n        compressed, tail, _ = payload",
    )
    orig = """            return channels(
                channel_parts(adjusted, mask), adjusted, self.params["channels"]
            )
        return layers"""
    assert text.count(orig) == 1
    text = text.replace(
        orig,
        """            layers = channels(
                channel_parts(adjusted, mask), adjusted, self.params["channels"]
            )
"""
        + finish.rstrip(),
    )
    assert len(text.encode()) <= 2**20
    ast.parse(text)
    dst = output / "compress.py"
    assert not dst.exists() or dst.read_text() == text
    dst.write_text(text)
    asset = output / "assets.pt"
    if not asset.exists():
        shutil.copyfile(BASE / "assets.pt", asset)
    assert digest(asset) == lock["assets.pt"] and asset.stat().st_size <= 100 * 2**20
    print(output)


if __name__ == "__main__":
    main()
