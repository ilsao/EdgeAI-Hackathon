"""Try causal differential coding for the per-position shared sketch."""

from pathlib import Path


def differential(raw):
    key = "    if len(pair) == 4:\n        return nibble_decode(pair, shape, bank)"
    assert raw.count(key) == 1
    raw = raw.replace(
        key,
        "    if len(pair)==5:\n        return latent_decode(pair,shape,bank)\n" + key,
    )
    trial = "            candidate = nibble_encode(x, bank=bank)"
    assert raw.count(trial) == 1
    raw = raw.replace(
        trial,
        trial
        + """
            if j==6:
                other=latent_encode(x,bank=bank)
                if archive_size(handoff(other))<archive_size(handoff(candidate)):
                    candidate=other""",
    )
    return raw + "\n\n" + Path(__file__).with_name("latent.inc").read_text()
