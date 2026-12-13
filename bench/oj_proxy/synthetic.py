"""Deterministic English records for four short-answer long-context tasks.

The caller supplies an independent random.Random for each document. Row counts
leave room for unrelated prose, with exact token budgeting done by the caller.
Keep blocks in order when interleaving prose, especially for the event logs.
"""

from itertools import product
from string import ascii_uppercase


_FIRST = (
    "Alice Aaron Boris Bianca Clara Cyrus Denis Diana Elias Esme Felix Flora "
    "George Gloria Helen Hugo Iris Isaac Jane Julian Kira Leon Mira Nadia "
    "Oscar Petra Quentin Rosa Simon Tessa Ursula Vera Walter Zoe"
).split()
_LAST = (
    "Archer Bell Carter Diaz Ellis Ford Green Hall Ito James Klein Lane "
    "Moore Novak Park Reed Singh Tan Urban Wells Young Shaw Patel Cole "
    "Baker Frost Jones Grant Kim Davis Ray Chen Silva Ruiz Murphy"
).split()
_PLACE = (
    "Alder Ash Badger Bear Birch Boulder Cedar Copper Eagle Elm Falcon Fern "
    "Fox Granite Heron Ivy Lake Laurel Maple Oak Otter Pine Red Rose Silver "
    "Spruce Stone Swan Tiger Willow Wolf Yellow"
).split()
_LAND = (
    "Beach Bend Bridge Brook Canyon Creek Falls Field Forest Gate Glen Harbor "
    "Hill Island Lake Marsh Meadow Mill Park Point Ridge Rock Shore Spring "
    "Square Station Trail Valley Wharf Wood"
).split()


def _names(rng, n, places=False):
    """Draw distinct two-word names without assuming corpus-specific entities."""
    a, b = (_PLACE, _LAND) if places else (_FIRST, _LAST)
    return [" ".join(pair) for pair in rng.sample(list(product(a, b)), n)]


def _codes(rng, n, prefix):
    """Distinct keys in one namespace, independent of the order of the rows."""
    return [f"{prefix}-{i:05d}" for i in rng.sample(range(10000, 100000), n)]


def _index(rows):
    """Reject colliding lookup keys instead of silently overwriting a record."""
    table = dict(rows)
    if len(table) != len(rows):
        raise ValueError("Duplicate identifier in a source table")
    return table


def _sections(rng, title, lines, width=6):
    """Shuffle within one source, keeping its heading on every separate page."""
    rng.shuffle(lines)
    return [
        title + "\n" + "\n".join(lines[j : j + width])
        for j in range(0, len(lines), width)
    ]


def _extract(i, rng, length):
    """Match both a branch and a filing period in a noisy financial register."""
    periods = ["March", "June", "September", "December"]
    sites = _names(rng, max(4, length // 288), places=True)
    keys = list(product(sites, periods))
    people = _names(rng, len(keys))
    claims = rng.sample(range(10000, 100000), 2 * len(keys))
    rows = [
        (key, (p, str(a), str(b)))
        for key, p, a, b in zip(keys, people, claims[::2], claims[1::2], strict=True)
    ]
    table = _index(rows)
    lines = [
        f"{site}, {month} | Reviewer: {name} | Requested: {a} | Approved: {b}"
        for (site, month), (name, a, b) in rows
    ]
    site, month = rng.choice(keys)
    column = i % 3
    question = (
        f"Who reviewed the {month} filing for {site}? Give the full name.",
        f"How many dollars did {site} request in {month}? Give digits only.",
        f"For the {month} report of {site}, what amount was approved in dollars? Give digits only.",
    )[column]
    blocks = _sections(rng, "Branch filings (amounts in dollars)", lines)
    return blocks, question, table[site, month][column]


def _integrate(i, rng, length):
    """Join three independently shuffled sources, forwards or backwards."""
    n = max(6, length // 116)
    people = _names(rng, n)
    destinations = _names(rng, n, places=True)
    permits = _codes(rng, n, "P")
    crates = _codes(rng, n, "C")
    relations = [
        list(zip(people, permits, strict=True)),
        list(zip(permits, crates, strict=True)),
        list(zip(crates, destinations, strict=True)),
    ]
    sources = [
        ("Permit registry", "Applicant {} holds permit {}."),
        ("Packing manifest", "Permit {} covers crate {}."),
        ("Freight routes", "Crate {} was delivered to {}."),
    ]
    blocks = []
    for rows, (title, fmt) in zip(relations, sources, strict=True):
        blocks.extend(_sections(rng, title, [fmt.format(a, b) for a, b in rows]))
    rng.shuffle(blocks)
    reverse = i % 2
    start = rng.choice(destinations if reverse else people)
    if reverse:
        question = rng.choice([
            f"Who held the permit for the crate delivered to {start}? Give the full name.",
            f"Which applicant's shipment arrived at {start}? Give the applicant's full name.",
        ])
    else:
        question = rng.choice([
            f"Where was the crate covered by {start}'s permit delivered? Give the full place name.",
            f"What was the final destination of {start}'s shipment? Give the place name.",
        ])
    answer = start
    for rows in relations[::-1] if reverse else relations:
        answer = _index([(b, a) for a, b in rows] if reverse else rows)[answer]
    return blocks, question, answer


def _trace(i, rng, length):
    """Trace a copied number through two snapshots and later overwrites."""
    n = max(5, length // 180)
    source, middle, final = [_codes(rng, n, prefix) for prefix in ("A", "B", "D")]
    values = iter(map(str, rng.sample(range(100000, 1000000), 3 * n)))
    events = [
        [("set", a, next(values)) for a in source],
        [("copy", b, a) for a, b in zip(source, middle, strict=True)],
        [("set", a, next(values)) for a in source],
        [("copy", d, b) for b, d in zip(middle, final, strict=True)],
        [("set", b, next(values)) for b in middle],
    ]
    initial = _index([(a, v) for _, a, v in events[0]])
    state, blocks = {}, []
    for number, group in enumerate(events, 1):
        lines = []
        for op, dest, arg in group:
            if op == "copy":
                state[dest] = state[arg]
                lines.append(f"Copy the reading of {arg} into {dest}.")
            else:
                state[dest] = arg
                lines.append(f"Set {dest} to {arg}.")
        # Writes within a phase are disjoint and never read a sibling write.
        blocks.extend(_sections(rng, f"Instrument log, phase {number}", lines))
    j = rng.randrange(n)
    answer = state[final[j]]
    if answer != initial[source[j]] or answer in (state[source[j]], state[middle[j]]):
        raise ValueError("Incorrect snapshot semantics")
    question = (
        f"After the final phase, what number is stored in {final[j]}?",
        f"Which reading does {final[j]} show at the end of the instrument log?",
    )[i % 2]
    return blocks, question + " A copy saves the value at that time. Give digits only.", answer


def _retrieve(i, rng, length):
    """Look up a unique random alphanumeric code among similar inventory entries."""
    n = max(12, length // 56)
    tags = _codes(rng, n, rng.choice(("BOX", "BIN", "LOT", "BAG")))
    seals = [
        "".join(rng.choices(ascii_uppercase, k=3)) + str(v) + rng.choice(ascii_uppercase)
        for v in rng.sample(range(10000, 100000), n)
    ]
    stock = _index(list(zip(tags, seals, strict=True)))
    lines = [f"Item {tag} | Seal code {v}" for tag, v in stock.items()]
    blocks = _sections(rng, "Inventory control sheet", lines, width=10)
    key = rng.choice(tags)
    question = (
        f"What is the seal code on item {key}?",
        f"Look up {key} in the inventory. Which seal identifier is recorded?",
        f"Transcribe the seal code associated with {key}.",
    )[i % 3]
    return blocks, question, stock[key]


def make(kind, i, rng, length):
    """Return ordered text blocks, a question and one short, unambiguous answer.

    length is the target length in Qwen tokens including the caller's prose.
    Every example is generated from scratch, without model calls or global RNG.
    """
    if not 4096 <= length <= 16384:
        raise ValueError("Expected a context of 4096 to 16384 tokens")
    build = {
        "extract": _extract, "integrate": _integrate,
        "trace": _trace, "retrieve": _retrieve,
    }[kind]
    blocks, question, answer = build(i, rng, length)
    if not answer or answer.casefold() in question.casefold():
        raise ValueError("Empty or leaked answer")
    if "\n".join(blocks).casefold().count(answer.casefold()) != 1:
        raise ValueError("Expected a unique answer in the generated records")
    return blocks, question, answer
