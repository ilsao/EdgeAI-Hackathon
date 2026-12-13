"""Build the context-mixing variant of asp_repeat, with 1,728 auxiliary bytes."""
from hashlib import sha256
from pathlib import Path

from build import materialize, swap
from repeat_build import program as repeat_program


HERE = Path(__file__).resolve().parent
HASH = "03b1b131a978fb2f8ab5dad97af2485cc68e272e2ce5b2505d59a74c5ce67575"


def program():
    old = repeat_program()
    if sha256(old.encode()).hexdigest() != HASH:
        raise ValueError("Unexpected asp_repeat source")
    raw = old[:old.index("\ndef row_sources(")]
    raw = swap(raw, "Contextual sharing of residual codewords.", "Nonlocal means over sparse correction rows.")
    raw = swap(raw, "    repeat_mix = 1.0", """    repeat_mix = 1.0
    neighborhood = 32
    donors = 3
    context_prev = 0.57
    context_left = 0.39
    context_next = 0.24
    context_mask = 0.35
    sharpness = 16.0
    min_similarity = 0.16""")
    raw = swap(raw, "        wire, labels, coeff = self.encode_packet(", "        wire, coeff = self.encode_packet(")
    raw = swap(raw, "        return self.repack(wire), labels, coeff", "        return self.repack(wire), coeff")
    raw = swap(raw, "        wire, labels, coeff = packet", "        wire, coeff = packet")
    raw = swap(raw, "        return (pack_wire(payload), None), labels, coeff", "        return (pack_wire(payload), None), coeff")
    raw = swap(raw, "support, groups, kv=kv, score=scores", "support, kv=kv, score=scores")
    raw = swap(raw, "                gram_groups(labels), scale=coeff", "                scale=coeff")
    return raw + (HERE / "sparse/nonlocal.inc").read_text()


if __name__ == "__main__":
    materialize("asp_nonlocal", program())

